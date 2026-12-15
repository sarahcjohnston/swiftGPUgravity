/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2026 Boon Kiat Oh (bkoh@kias.re.kr)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published
 * by the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 *
 ******************************************************************************/
/*
 * testGpuHydroRecursion: decisions of the GPU hydro recursion (where the
 * recursion stops, the CPU fallback at a level, and which tasks are
 * offloaded) in small fixtures. It does not run the CPU fallback, the device
 * kernels or the unpack, and does not count interactions.
 *
 * A particle's level is set by cell_set_part_h_depth() from the float bounds
 * h_min_allowed <= h < h_max_allowed. The recursion decides whether to go
 * below a cell with kernel_gamma * h_max < 0.5 * dmin. The two are rounded
 * differently, so a particle with h at the boundary between two levels can be
 * assigned to the parent level while the recursion still descends. The GPU
 * unpack only keeps particles whose level is at least the leaf's level, so
 * such a particle is updated by neither a GPU leaf nor the CPU fallback.
 *
 * For the configured kernel the test searches a parent cell size for which
 * this happens and checks the particle at the boundary value of h and at the
 * neighbouring floats:
 *  - force: the real runner_doself_gpu_recurse() and
 * runner_dopair_gpu_recurse() are run on a split parent (and on a pair of split
 * parents); every leaf holding the particle must keep it under the unpack rule
 * and be at the particle's own level (the particle sets h_max);
 *  - density and gradient: the recursion's own decision functions are called
 *    (descend, CPU fallback at this level) and the particle must be updated
 *    exactly once: by the CPU fallback or by the GPU leaves, never both, never
 *    neither. (testGpuHydroPairs runs the fallback in its mixed case.)
 * It also checks that the force recursion stops at a parent when any of the
 * smoothing lengths or drifts it must account for (recorded at unskip time,
 * current, of all particles) is too large, and that tasks whose cells hold
 * an active particle grown beyond them are not offloaded.
 * No GPU is needed: nothing is launched.
 */
/* Config parameters. */
#include <config.h>

/* System includes. */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Local includes. */
#include "swift.h"

/* CPU branch declarations and GPU recursion. */
#include "hydro_recursion.h"

static struct engine eng;
static struct space spc;
static struct runner run;
static struct scheduler sched;
static struct gpu_offload_data buf;

static void *xalloc(size_t align, size_t bytes) {
  void *p = NULL;
  if (posix_memalign(&p, align, bytes) != 0) error("allocation failed");
  bzero(p, bytes);
  return p;
}

/* Bounds of a cell as space_regrid() (top level) and space_split() (progeny)
 * set them. */
static void set_bounds(struct cell *c, const float dmin) {
  c->dmin = dmin;
  c->h_min_allowed = c->dmin * 0.5 * (1. / kernel_gamma);
  c->h_max_allowed = c->dmin * (1. / kernel_gamma);
}

/* A split cell of size D at loc with 8 progeny; the particles are given to
 * progeny[k_target]. */
static struct cell *make_split_cell(const double loc[3], const float D,
                                    struct part *parts, const int count,
                                    const int k_target) {
  struct cell *c = xalloc(cell_align, sizeof(struct cell));
  for (int d = 0; d < 3; d++) {
    c->loc[d] = loc[d];
    c->width[d] = D;
  }
  set_bounds(c, D);
  c->depth = 0;
  c->split = 1;
  c->hydro.count = count;
  c->hydro.parts = parts;
  c->hydro.ti_end_min = eng.ti_current;
  for (int k = 0; k < 8; k++) {
    struct cell *cp = xalloc(cell_align, sizeof(struct cell));
    for (int d = 0; d < 3; d++) cp->width[d] = c->width[d] / 2;
    cp->loc[0] = c->loc[0] + ((k & 4) ? cp->width[0] : 0.);
    cp->loc[1] = c->loc[1] + ((k & 2) ? cp->width[1] : 0.);
    cp->loc[2] = c->loc[2] + ((k & 1) ? cp->width[2] : 0.);
    set_bounds(cp, c->dmin / 2);
    cp->depth = c->depth + 1;
    cp->split = 0;
    cp->parent = c;
    cp->hydro.ti_end_min = eng.ti_current;
    cp->hydro.parts = parts;
    cp->hydro.count = (k == k_target) ? count : 0;
    c->progeny[k] = cp;
  }
  return c;
}

/* Smoothing-length bookkeeping of a cell and its progeny after the ghost. */
static void set_h(struct cell *c) {
  float hmax = 0.f;
  for (int i = 0; i < c->hydro.count; i++)
    hmax = fmaxf(hmax, c->hydro.parts[i].h);
  c->hydro.h_max = c->hydro.h_max_old = c->hydro.h_max_active = hmax;
  c->hydro.dx_max_part = 0.f;
  for (int k = 0; k < 8; k++) {
    struct cell *cp = c->progeny[k];
    if (cp == NULL) continue;
    float hp = 0.f;
    for (int i = 0; i < cp->hydro.count; i++)
      hp = fmaxf(hp, cp->hydro.parts[i].h);
    cp->hydro.h_max = cp->hydro.h_max_old = cp->hydro.h_max_active = hp;
    cp->hydro.dx_max_part = 0.f;
    for (int i = 0; i < cp->hydro.count; i++)
      cell_set_part_h_depth(&cp->hydro.parts[i], cp);
  }
}

static void reset_leaves(void) {
  buf.md.n_leaves = 0;
  buf.md.task_n_leaves = 0;
}

/* Is p one of the particles of c? (Equality only: the cells of a pair use
 * separate arrays, which must not be compared with < or >.) */
static int in_cell(const struct part *p, const struct cell *c) {
  for (int i = 0; i < c->hydro.count; i++)
    if (&c->hydro.parts[i] == p) return 1;
  return 0;
}

/* Number of leaves holding p, how many of them drop it under the unpack
 * rule (gpu_unpack_part_*: keep only depth_h >= leaf depth), and how many
 * are not at depth_h of p. In these fixtures p sets h_max of its cells, so
 * the force recursion must stop exactly at its level: deeper leaves drop
 * it, shallower ones mean the recursion stopped too early. */
static void leaf_coverage(const struct part *p, int *n_hold, int *n_drop,
                          int *n_wrong_depth) {
  *n_hold = *n_drop = *n_wrong_depth = 0;
  for (int i = 0; i < buf.md.task_n_leaves; i++) {
    const struct cell *ci = buf.md.ci_leaves[i];
    const struct cell *cj = buf.md.cj_leaves[i];
    const struct cell *cells[2] = {ci, cj};
    for (int s = 0; s < (ci == cj ? 1 : 2); s++) {
      if (!in_cell(p, cells[s])) continue;
      (*n_hold)++;
      if (part_get_depth_h(p) < cells[s]->depth) (*n_drop)++;
      if (part_get_depth_h(p) != cells[s]->depth) (*n_wrong_depth)++;
    }
  }
}

static int n_fail = 0;

/* One self-task case: target particle with smoothing length h in a parent of
 * size D, plus a small neighbour. */
static void check_self(const float D, const float h, const char *label) {
  struct part *parts = xalloc(part_align, 2 * sizeof(struct part));
  const double loc[3] = {10., 10., 10.};
  for (int i = 0; i < 2; i++) {
    parts[i].id = i;
    parts[i].time_bin = 1;
    for (int d = 0; d < 3; d++) parts[i].x[d] = loc[d] + 0.25 * D;
  }
  parts[0].h = h;
  parts[1].x[0] += 0.01 * D;
  parts[1].h = 0.01f * h;
  struct cell *c = make_split_cell(loc, D, parts, 2, /*k_target=*/0);
  set_h(c);
  const struct part *p = &parts[0];

  /* Force: the real recursion, no CPU fallback. */
  reset_leaves();
  runner_doself_gpu_recurse(&run, &sched, &buf, c, 0, 0, task_subtype_force);
  int n_hold, n_drop, n_wrong;
  leaf_coverage(p, &n_hold, &n_drop, &n_wrong);
  const int ok_f = n_hold > 0 && n_drop == 0 && n_wrong == 0;
  printf("  [self %s] split=%d subself2=%d has_parts=%d leaves:", label,
         c->split, cell_can_recurse_in_subself2_hydro_task(c),
         runner_gpu_level_has_parts(c));
  for (int i = 0; i < buf.md.task_n_leaves; i++)
    printf(" (%d,%d)", buf.md.ci_leaves[i]->depth, buf.md.cj_leaves[i]->depth);
  printf("\n");

  /* Density and gradient: the recursion's decisions at the parent. */
  int ok_dg = 1;
  const enum task_subtypes sub[2] = {task_subtype_density,
                                     task_subtype_gradient};
  for (int t = 0; t < 2; t++) {
    const int descend = runner_gpu_can_recurse_self(c, sub[t]);
    int cpu = 0, gpu = 0;
    if (!descend) {
      gpu = part_get_depth_h(p) >= c->depth;
    } else {
      const int fallback = runner_gpu_level_has_large_parts_self(c, sub[t]);
      cpu = fallback && part_get_depth_h(p) == c->depth;
      gpu = part_get_depth_h(p) >= c->depth + 1;
    }
    if (cpu + gpu != 1) ok_dg = 0;
  }

  printf(
      "self %-9s h=%a depth_h=%d gamma*h %s 0.5*dmin: force leaves=%d "
      "dropped=%d wrong-depth=%d %s; density/gradient %s\n",
      label, h, part_get_depth_h(p),
      kernel_gamma * h < 0.5f * c->dmin ? "<" : ">=", n_hold, n_drop, n_wrong,
      ok_f ? "ok" : "FAIL", ok_dg ? "ok" : "FAIL");
  if (!ok_f || !ok_dg) n_fail++;
}

/* One pair-task case (force): two split parents side by side along x; the
 * target sits in the progeny of the first that faces the second. */
static void check_pair(const float D, const float h, const char *label) {
  struct part *pa = xalloc(part_align, sizeof(struct part));
  struct part *pb = xalloc(part_align, sizeof(struct part));
  const double loc_a[3] = {10., 10., 10.};
  const double loc_b[3] = {10. + D, 10., 10.};
  pa->id = 0;
  pa->time_bin = 1;
  pa->x[0] = loc_a[0] + 0.9 * D;
  pa->x[1] = loc_a[1] + 0.25 * D;
  pa->x[2] = loc_a[2] + 0.25 * D;
  pa->h = h;
  pb->id = 1;
  pb->time_bin = 1;
  pb->x[0] = loc_b[0] + 0.1 * D;
  pb->x[1] = loc_b[1] + 0.25 * D;
  pb->x[2] = loc_b[2] + 0.25 * D;
  pb->h = 0.01f * h;
  struct cell *ca = make_split_cell(loc_a, D, pa, 1, /*k_target=*/4);
  struct cell *cb = make_split_cell(loc_b, D, pb, 1, /*k_target=*/0);
  set_h(ca);
  set_h(cb);

  reset_leaves();
  runner_dopair_gpu_recurse(&run, &sched, &buf, ca, cb, 0, 0,
                            task_subtype_force);
  int n_hold, n_drop, n_wrong;
  leaf_coverage(pa, &n_hold, &n_drop, &n_wrong);
  const int ok = n_hold > 0 && n_drop == 0 && n_wrong == 0;
  printf(
      "pair %-9s h=%a depth_h=%d: force leaves=%d dropped=%d "
      "wrong-depth=%d %s\n",
      label, h, part_get_depth_h(pa), n_hold, n_drop, n_wrong,
      ok ? "ok" : "FAIL");
  if (!ok) n_fail++;
}

/* Force recursion with a conservative smoothing length and drift: a target
 * well inside the child level (h = 0.2 in a parent of size 4), and one bound
 * of the parent cell(s) raised so that the parent must not be split:
 *   0: nothing raised (the recursion descends),
 *   1: h_max_old (h has shrunk since unskip; the previous GPU criterion),
 *   2: h_max of all particles (a large inactive particle),
 *   3: dx_max_part_old (pair only; the CPU criterion),
 *   4: dx_max_part, the current drift (pair only).
 * Checks that the force leaves are all at the parent level when a bound was
 * raised, and all below it otherwise. */
static void check_force_stop(const int pair, const int which,
                             const char *label) {
  const float D = 4.f, h = 0.2f;
  struct part *pa = xalloc(part_align, sizeof(struct part));
  struct part *pb = xalloc(part_align, sizeof(struct part));
  const double loc_a[3] = {10., 10., 10.};
  const double loc_b[3] = {10. + D, 10., 10.};
  pa->id = 0;
  pa->time_bin = 1;
  pa->x[0] = loc_a[0] + 0.9 * D;
  pa->x[1] = loc_a[1] + 0.25 * D;
  pa->x[2] = loc_a[2] + 0.25 * D;
  pa->h = h;
  pb->id = 1;
  pb->time_bin = 1;
  pb->x[0] = loc_b[0] + 0.1 * D;
  pb->x[1] = loc_b[1] + 0.25 * D;
  pb->x[2] = loc_b[2] + 0.25 * D;
  pb->h = h;
  struct cell *ca = make_split_cell(loc_a, D, pa, 1, /*k_target=*/4);
  struct cell *cb = make_split_cell(loc_b, D, pb, 1, /*k_target=*/0);
  set_h(ca);
  set_h(cb);
  ca->hydro.dx_max_part_old = 0.f;
  cb->hydro.dx_max_part_old = 0.f;

  /* Raised values: kernel_gamma * 1.2 and 1.9 + kernel_gamma * 0.2 are above
   * 0.5 * D = 2 for both kernels. */
  if (which == 1) ca->hydro.h_max_old = 1.2f;
  if (which == 2) ca->hydro.h_max = 1.2f;
  if (which == 3) ca->hydro.dx_max_part_old = 1.9f;
  if (which == 4) ca->hydro.dx_max_part = 1.9f;

  reset_leaves();
  if (pair)
    runner_dopair_gpu_recurse(&run, &sched, &buf, ca, cb, 0, 0,
                              task_subtype_force);
  else
    runner_doself_gpu_recurse(&run, &sched, &buf, ca, 0, 0, task_subtype_force);
  const int expect_stop = which != 0;
  int n_parent = 0, n_child = 0;
  for (int i = 0; i < buf.md.task_n_leaves; i++) {
    if (buf.md.ci_leaves[i]->depth == 0 && buf.md.cj_leaves[i]->depth == 0)
      n_parent++;
    else
      n_child++;
  }
  const int ok =
      buf.md.task_n_leaves > 0 && (expect_stop ? n_child == 0 : n_parent == 0);
  printf("%s force %-22s leaves at parent=%d below=%d (expected %s) %s\n",
         pair ? "pair" : "self", label, n_parent, n_child,
         expect_stop ? "parent" : "below", ok ? "ok" : "FAIL");
  if (!ok) n_fail++;
}

/* Offload decision for a task whose cell holds an active particle that has
 * grown beyond it (h_max_active >= h_max_allowed): such tasks run on the
 * CPU. Top-level cells (depth 0) are exempt. */
static void check_task_cells(void) {
  struct part *parts = xalloc(part_align, sizeof(struct part));
  const double loc_a[3] = {10., 10., 10.};
  const double loc_b[3] = {14., 10., 10.};
  struct cell *ca = make_split_cell(loc_a, 4.f, parts, 0, 0);
  struct cell *cb = make_split_cell(loc_b, 4.f, parts, 0, 0);
  struct cell *a1 = ca->progeny[4], *b1 = cb->progeny[0];
  struct task t;
  memset(&t, 0, sizeof(t));
  int ok = 1;

  /* Self task on a child cell: just below and at its upper bound. */
  t.ci = a1;
  t.cj = NULL;
  a1->hydro.h_max_active = nextafterf(a1->h_max_allowed, 0.f);
  const int self_below = runner_gpu_can_offload_hydro_task(&t);
  a1->hydro.h_max_active = a1->h_max_allowed;
  const int self_at = runner_gpu_can_offload_hydro_task(&t);
  ok &= self_below == 1 && self_at == 0;

  /* Pair task on two child cells: only the second has grown. */
  a1->hydro.h_max_active = 0.1f;
  b1->hydro.h_max_active = b1->h_max_allowed;
  t.cj = b1;
  const int pair_cj = runner_gpu_can_offload_hydro_task(&t);
  b1->hydro.h_max_active = 0.1f;
  const int pair_none = runner_gpu_can_offload_hydro_task(&t);
  ok &= pair_cj == 0 && pair_none == 1;

  /* Top-level cell: depth_h cannot be smaller than 0. */
  t.ci = ca;
  t.cj = NULL;
  ca->hydro.h_max_active = 2.f * ca->h_max_allowed;
  const int top = runner_gpu_can_offload_hydro_task(&t);
  ok &= top == 1;

  printf(
      "task cells: self below bound=%d at bound=%d; pair with grown cj=%d, "
      "none=%d; top level=%d (1 = offload) %s\n",
      self_below, self_at, pair_cj, pair_none, top, ok ? "ok" : "FAIL");
  if (!ok) n_fail++;
}

int main(int argc, char *argv[]) {

  eng.ti_current = 8;
  eng.max_active_bin = num_time_bins;
  spc.periodic = 0;
  for (int d = 0; d < 3; d++) spc.dim[d] = 1000.;
  eng.s = &spc;
  run.e = &eng;
  buf.md.params.leaf_buffer_size = 1024;
  buf.md.ci_leaves = xalloc(64, 1024 * sizeof(struct cell *));
  buf.md.cj_leaves = xalloc(64, 1024 * sizeof(struct cell *));

  printf("kernel: %s, gamma = %a\n", kernel_name, kernel_gamma);

  /* Search for a parent size D whose child bound h_b = h_max_allowed(child)
   * puts a particle with h = h_b at the parent level while
   * kernel_gamma * h_b < 0.5 * D (the recursion descends). */
  float D_hit = 0.f;
  for (float D = 4.f; D < 8.f && D_hit == 0.f; D = nextafterf(D, 8.f)) {
    struct cell child;
    set_bounds(&child, D / 2);
    const float hb = child.h_max_allowed;
    if (kernel_gamma * hb < 0.5f * D) D_hit = D;
  }
  if (D_hit == 0.f) {
    printf("no boundary case found for this kernel in [4, 8)\n");
#if defined(WENDLAND_C2_KERNEL)
    /* There is one for Wendland C2 (dmin = 0x1.efbe0cp+2); not finding it
     * means the bounds are computed differently and the test is void. */
    n_fail++;
#endif
  } else {
    struct cell child;
    set_bounds(&child, D_hit / 2);
    const float hb = child.h_max_allowed;
    printf("boundary case: parent dmin = %a, h_b = h_max_allowed(child) = %a\n",
           D_hit, hb);
    check_self(D_hit, nextafterf(hb, 0.f), "h_b - ulp");
    check_self(D_hit, hb, "h_b");
    check_self(D_hit, nextafterf(hb, 2.f * hb), "h_b + ulp");
    check_pair(D_hit, nextafterf(hb, 0.f), "h_b - ulp");
    check_pair(D_hit, hb, "h_b");
    check_pair(D_hit, nextafterf(hb, 2.f * hb), "h_b + ulp");
  }

  /* An ordinary case well inside the child level, and one well above it. */
  check_self(4.f, 0.2f, "small h");
  check_self(4.f, 1.5f, "large h");
  check_pair(4.f, 0.2f, "small h");
  check_pair(4.f, 1.5f, "large h");

  /* Conservative force bounds. */
  check_force_stop(0, 0, "control");
  check_force_stop(0, 1, "h_max_old raised");
  check_force_stop(0, 2, "h_max (all) raised");
  check_force_stop(1, 0, "control");
  check_force_stop(1, 1, "h_max_old raised");
  check_force_stop(1, 2, "h_max (all) raised");
  check_force_stop(1, 3, "dx_max_part_old raised");
  check_force_stop(1, 4, "dx_max_part raised");

  /* Tasks with particles grown beyond their cells run on the CPU. */
  check_task_cells();

  printf(n_fail ? "TEST_GPU_HYDRO_RECURSION_FAILED (%d cases)\n"
                : "TEST_GPU_HYDRO_RECURSION_PASSED\n",
         n_fail);
  return n_fail ? 1 : 0;
}
