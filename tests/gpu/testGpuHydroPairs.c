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
 * testGpuHydroPairs: hand-built cells are packed with the production pack
 * functions, run through the production GPU launch functions, unpacked with
 * the production unpack functions and compared, particle by particle, with
 * the CPU SPHENIX interaction functions (plus the chemistry and time-bin
 * hooks) applied to the same particles with the CPU loops' selection rules.
 *
 * Scenarios (argv[1], default "all"):
 *   base      two neighbouring cells, target-parallel GPU path
 *   asym      300 + 40 particles, source-parallel GPU path
 *   inhibited some particles inhibited, with huge mass, metals and (in the
 *             device buffer) the smallest time bin: they must be excluded
 *             from every sum and from the time-bin minimum
 *   zero      distinct particles at exactly the same position
 *   hash      one self-interacting cell; prints hashes of the raw result
 *             buffers (deterministic: one accumulation per particle)
 *   mixed     two split cells, each with a particle that has grown since
 *             unskip. Combine the CPU parent sums with the GPU child sums.
 *   crosslevel (T2, with the current-h force leaves of P7) two cells at
 *             depth 1 holding a few particles of that level (kernel almost
 *             as large as the cell) and many small particles of a deeper
 *             level. In the force loop the small particles must receive the
 *             terms of large neighbours whose kernel contains them although
 *             their own does not. The reference is the complete sum over
 *             all pairs with r < max(H_i, H_j) (not the CPU multi-level
 *             recursion). No particle is below the cell's level, so the
 *             unpack filter must keep every active particle.
 */
/* Config parameters. */
#include <config.h>

/* System includes. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Local includes. */
#include "swift.h"
#include "timestep_limiter_iact.h"

/* GPU includes. */
#include "cuda/gpu_part_pack_functions.h"
#include "cuda/gpu_part_structs.h"
#include "hydro_recursion.h"

void test_gpu_hydro_sizes(size_t out[6]);
int gpu_upload_kernel_hydro_tables(void);
int test_gpu_have_device(void);
int test_gpu_hydro_launch(int which, const void *send, size_t send_bytes,
                          void *recv, size_t recv_bytes, const int *cells4,
                          int n_leaves, const int *blocks2, int n_blocks,
                          const double dim[3], float a, float H, int tester);

#define BS 64 /* GPU_THREAD_BLOCK_SIZE */

static unsigned long long rng_state = 88172645463325252ULL;
static double rnd(void) { /* xorshift64, uniform in [0, 1) */
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return (double)(rng_state >> 11) / 9007199254740992.0;
}
static float rndf(float lo, float hi) { return lo + (hi - lo) * (float)rnd(); }

static const float cosmo_a = 0.5f, cosmo_H = 1.3f;

/* T2: pairs of the force reference in which particle i lies outside its own
 * kernel, inside the kernel of j, and j belongs to a shallower level. */
static long long n_cross_gather = 0;
static const double cell_L = 1.0;

struct setup {
  int n[2];            /* particle counts of cells A and B */
  struct part *gpu[2]; /* particles updated through the GPU path */
  struct part *ref[2]; /* particles updated by the CPU functions */
  struct part *pre[2]; /* state before the loop */
  struct cell *c[2];
  int self_only; /* only the self interaction of cell A */
};

static void *xalloc(size_t align, size_t bytes) {
  void *p = NULL;
  if (posix_memalign(&p, align, bytes) != 0) error("allocation failed");
  bzero(p, bytes);
  return p;
}

static void make_cells(struct setup *s, int nA, int nB, int self_only) {
  s->n[0] = nA;
  s->n[1] = nB;
  s->self_only = self_only;
  for (int k = 0; k < 2; k++) {
    s->gpu[k] = xalloc(part_align, sizeof(struct part) * s->n[k]);
    s->ref[k] = xalloc(part_align, sizeof(struct part) * s->n[k]);
    s->pre[k] = xalloc(part_align, sizeof(struct part) * s->n[k]);
    s->c[k] = xalloc(cell_align, sizeof(struct cell));
    s->c[k]->loc[0] = 3. + k * cell_L;
    s->c[k]->loc[1] = 5.;
    s->c[k]->loc[2] = 7.;
    s->c[k]->depth = 0;
    s->c[k]->hydro.count = s->n[k];
    s->c[k]->hydro.parts = s->gpu[k];
    for (int i = 0; i < s->n[k]; i++) {
      struct part *p = &s->gpu[k][i];
      p->id = 1000 * k + i;
      for (int d = 0; d < 3; d++) {
        p->x[d] = s->c[k]->loc[d] + cell_L * rnd();
        p->v[d] = rndf(-1.f, 1.f);
      }
      p->mass = rndf(0.8f, 1.2f);
      p->h = rndf(0.12f, 0.22f);
      p->u = rndf(1.f, 2.f);
      p->time_bin = (timebin_t)(1 + (int)(5. * rnd()));
      p->depth_h = 0;
#if defined(CHEMISTRY_EAGLE)
      float tot = 0.f;
      for (int e = 0; e < chemistry_element_count; e++) {
        p->chemistry_data.metal_mass_fraction[e] = rndf(0.f, 0.1f);
        if (e >= 2) tot += p->chemistry_data.metal_mass_fraction[e];
      }
      p->chemistry_data.metal_mass_fraction_total = tot;
      p->chemistry_data.iron_mass_fraction_from_SNIa = rndf(0.f, 0.01f);
#endif
    }
  }
}

/* Per-loop particle state, set identically before the GPU and CPU paths. */
static void prepare(struct setup *s, int loop) {
  for (int k = 0; k < 2; k++)
    for (int i = 0; i < s->n[k]; i++) {
      struct part *p = &s->gpu[k][i];
      if (loop == 0) {
        p->rho = 0.f;
        p->density.wcount = 0.f;
        p->density.wcount_dh = 0.f;
        p->density.rho_dh = 0.f;
        p->density.rot_v[0] = p->density.rot_v[1] = p->density.rot_v[2] = 0.f;
        p->viscosity.div_v = 0.f;
#if defined(CHEMISTRY_EAGLE)
        for (int e = 0; e < chemistry_element_count; e++)
          p->chemistry_data.smoothed_metal_mass_fraction[e] = 0.f;
        p->chemistry_data.smoothed_metal_mass_fraction_total = 0.f;
        p->chemistry_data.smoothed_iron_mass_fraction_from_SNIa = 0.f;
#endif
      } else {
        p->rho = rndf(1.f, 3.f);
        p->force.f = rndf(-0.1f, 0.1f);
        p->force.pressure = rndf(1.f, 3.f);
        p->force.soundspeed = rndf(1.f, 2.f);
        p->force.balsara = rndf(0.f, 1.f);
        p->viscosity.alpha = rndf(0.1f, 1.f);
        p->diffusion.alpha = rndf(0.f, 1.f);
        p->force.h_dt = 0.f;
        if (loop == 1) {
          p->viscosity.v_sig = 2.f * p->force.soundspeed;
          p->diffusion.laplace_u = 0.f;
          p->force.alpha_visc_max_ngb = p->viscosity.alpha;
        } else {
          p->viscosity.v_sig = rndf(2.f, 4.f);
          p->force.alpha_visc_max_ngb = 1.f;
          p->a_hydro[0] = p->a_hydro[1] = p->a_hydro[2] = 0.f;
          p->u_dt = 0.f;
          p->limiter_data.min_ngb_time_bin = num_time_bins + 1;
        }
      }
    }
  for (int k = 0; k < 2; k++) {
    memcpy(s->ref[k], s->gpu[k], sizeof(struct part) * s->n[k]);
    memcpy(s->pre[k], s->gpu[k], sizeof(struct part) * s->n[k]);
  }
}

/* CPU reference: the selection rules of DOSELF/DOPAIR (inhibited particles
 * skipped as i and as j; r2 < hig2 for density and gradient; r2 < hig2 or
 * r2 < hjg2 for force) with the non-symmetric interaction functions. The
 * neighbour data are read from the pre-loop state, as on the GPU. */
static void reference(struct setup *s, int loop, const struct engine *e) {
  const double *loc = s->c[0]->loc;
  const int ncell = s->self_only ? 1 : 2;
  for (int ki = 0; ki < ncell; ki++)
    for (int i = 0; i < s->n[ki]; i++) {
      struct part *pi = &s->ref[ki][i];
      if (part_is_inhibited(pi, e)) continue;
      if (!part_is_active(pi, e)) continue;
      const float hi = pi->h, hig2 = hi * hi * kernel_gamma2;
      const float pix[3] = {(float)(pi->x[0] - loc[0]),
                            (float)(pi->x[1] - loc[1]),
                            (float)(pi->x[2] - loc[2])};
      for (int kj = 0; kj < ncell; kj++)
        for (int j = 0; j < s->n[kj]; j++) {
          if (ki == kj && i == j) continue;
          struct part *pj = &s->pre[kj][j];
          if (part_is_inhibited(pj, e)) continue;
          const float hj = pj->h, hjg2 = hj * hj * kernel_gamma2;
          const float pjx[3] = {(float)(pj->x[0] - loc[0]),
                                (float)(pj->x[1] - loc[1]),
                                (float)(pj->x[2] - loc[2])};
          const float dx[3] = {pix[0] - pjx[0], pix[1] - pjx[1],
                               pix[2] - pjx[2]};
          const float r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
          if (loop == 0) {
            if (r2 < hig2) {
              runner_iact_nonsym_density(r2, dx, hi, hj, pi, pj, cosmo_a,
                                         cosmo_H);
              runner_iact_nonsym_chemistry(r2, dx, hi, hj, pi, pj, cosmo_a,
                                           cosmo_H);
            }
          } else if (loop == 1) {
            if (r2 < hig2)
              runner_iact_nonsym_gradient(r2, dx, hi, hj, pi, pj, cosmo_a,
                                          cosmo_H);
          } else {
            if (r2 < hig2 || r2 < hjg2) {
              if (r2 >= hig2 && pj->depth_h < pi->depth_h) n_cross_gather++;
              runner_iact_nonsym_force(r2, dx, hi, hj, pi, pj, cosmo_a,
                                       cosmo_H);
              runner_iact_nonsym_timebin(r2, dx, hi, hj, pi, pj, cosmo_a,
                                         cosmo_H);
            }
          }
        }
    }
}

static unsigned long long fnv(const void *buf, size_t n) {
  const unsigned char *b = (const unsigned char *)buf;
  unsigned long long h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; i++) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
  return h;
}

/* GPU path: pack -> launch -> unpack, with the production functions. */
static int gpu_path(struct setup *s, int loop, const struct engine *e,
                    int dead_timebin_one, int print_hash) {

  const int nA = s->n[0], nB = s->n[1];
  const int startA = 0, endA = nA + 1, startB = nA + 1, endB = nA + nB + 2;
  const int slots = s->self_only ? endA : endB;
  size_t sz[6];
  test_gpu_hydro_sizes(sz);
  const size_t send_bytes = sz[2 * loop] * slots;
  const size_t recv_bytes = sz[2 * loop + 1] * slots;
  void *send = xalloc(64, send_bytes), *recv = xalloc(64, recv_bytes);

  if (loop == 0) {
    if (sz[0] != sizeof(struct gpu_part_send_d) ||
        sz[1] != sizeof(struct gpu_part_recv_d))
      error("host/device density struct sizes differ");
    gpu_pack_part_density(s->c[0], (struct gpu_part_send_d *)send, startA);
    if (!s->self_only)
      gpu_pack_part_density(s->c[1], (struct gpu_part_send_d *)send, startB);
  } else if (loop == 1) {
    if (sz[2] != sizeof(struct gpu_part_send_g) ||
        sz[3] != sizeof(struct gpu_part_recv_g))
      error("host/device gradient struct sizes differ");
    gpu_pack_part_gradient(s->c[0], (struct gpu_part_send_g *)send, startA);
    if (!s->self_only)
      gpu_pack_part_gradient(s->c[1], (struct gpu_part_send_g *)send, startB);
  } else {
    if (sz[4] != sizeof(struct gpu_part_send_f) ||
        sz[5] != sizeof(struct gpu_part_recv_f))
      error("host/device force struct sizes differ");
    gpu_pack_part_force(s->c[0], (struct gpu_part_send_f *)send, startA);
    if (!s->self_only)
      gpu_pack_part_force(s->c[1], (struct gpu_part_send_f *)send, startB);
    /* Device-level probe: give every inhibited slot the smallest possible
     * time bin. If the kernels did not skip it, it would win every
     * time-bin minimum. */
    if (dead_timebin_one) {
      struct gpu_part_send_f *sf = (struct gpu_part_send_f *)send;
      for (int k = 0; k < 2; k++)
        for (int i = 0; i < s->n[k]; i++)
          if (part_is_inhibited(&s->gpu[k][i], e))
            sf[(k ? startB : startA) + i].p_data.timebin_minngbtimebin.x = 1;
    }
  }

  /* Leaf list: self A, self B, pair A-B */
  int cells4[12], n_leaves = 0;
  int blocks2[2 * 64], n_blocks = 0;
  const int leaf_i[3][2] = {{startA, endA}, {startB, endB}, {startA, endA}};
  const int leaf_j[3][2] = {{startA, endA}, {startB, endB}, {startB, endB}};
  const int leaf_n[3] = {nA, nB, nA > nB ? nA : nB};
  const int nl = s->self_only ? 1 : 3;
  for (int l = 0; l < nl; l++) {
    cells4[4 * l + 0] = leaf_i[l][0];
    cells4[4 * l + 1] = leaf_i[l][1];
    cells4[4 * l + 2] = leaf_j[l][0];
    cells4[4 * l + 3] = leaf_j[l][1];
    const int nb = (leaf_n[l] + BS - 1) / BS, first = n_blocks;
    for (int b = 0; b < nb; b++) {
      blocks2[2 * n_blocks + 0] = l;
      blocks2[2 * n_blocks + 1] = first;
      n_blocks++;
    }
    n_leaves++;
  }

  const double dim[3] = {1000., 1000., 1000.};
  if (test_gpu_hydro_launch(loop, send, send_bytes, recv, recv_bytes, cells4,
                            n_leaves, blocks2, n_blocks, dim, cosmo_a, cosmo_H,
                            /*tester=*/0))
    exit(99); /* The launch helper printed the CUDA error. */

  if (print_hash)
    printf("HASH loop=%d recv_bytes=%zu fnv=%016llx\n", loop, recv_bytes,
           fnv(recv, recv_bytes));

  for (int k = 0; k < (s->self_only ? 1 : 2); k++) {
    const int ind = k ? startB : startA;
    if (loop == 0)
      gpu_unpack_part_density(s->c[k], (struct gpu_part_recv_d *)recv, ind,
                              s->n[k], e);
    else if (loop == 1)
      gpu_unpack_part_gradient(s->c[k], (struct gpu_part_recv_g *)recv, ind,
                               s->n[k], e);
    else
      gpu_unpack_part_force(s->c[k], (struct gpu_part_recv_f *)recv, ind,
                            s->n[k], e);
  }
  free(send);
  free(recv);
  return 0;
}

/* Compare one field. Tolerance: |gpu - cpu| <= 1e-4 max(|cpu|, RMS(cpu)). */
struct field_stats {
  const char *name;
  double sum2;
  double max_abs, max_rel;
  int n, n_bad, n_nonfinite;
};
#define NFIELD 32
static struct field_stats fs[NFIELD];
static int nfs = 0;
static double *vg[NFIELD], *vr[NFIELD];
static int cap = 0;

static void add_value(const char *name, int idx, double g, double r) {
  int f = -1;
  for (int k = 0; k < nfs; k++)
    if (strcmp(fs[k].name, name) == 0) f = k;
  if (f < 0) {
    f = nfs++;
    bzero(&fs[f], sizeof(fs[f]));
    fs[f].name = name;
    vg[f] = (double *)malloc(sizeof(double) * cap);
    vr[f] = (double *)malloc(sizeof(double) * cap);
  }
  vg[f][fs[f].n] = g;
  vr[f][fs[f].n] = r;
  fs[f].n++;
  (void)idx;
}

/* Finite test on the bit pattern: CFLAGS contain -ffast-math, under which
 * the compiler may assume isfinite() is always true. */
static int is_finite_bits(const double x) {
  uint64_t b;
  memcpy(&b, &x, sizeof(b));
  return (b & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

static int finish_fields(void) {
  int bad = 0;
  for (int f = 0; f < nfs; f++) {
    double s2 = 0.;
    for (int i = 0; i < fs[f].n; i++) s2 += vr[f][i] * vr[f][i];
    const double rms = sqrt(s2 / (fs[f].n > 0 ? fs[f].n : 1));
    for (int i = 0; i < fs[f].n; i++) {
      const double g = vg[f][i], r = vr[f][i];
      if (!is_finite_bits(g) || !is_finite_bits(r)) {
        fs[f].n_nonfinite++;
        continue;
      }
      const double d = fabs(g - r);
      const double scale = fabs(r) > rms ? fabs(r) : rms;
      const double rel = scale > 0. ? d / scale : (d > 0. ? 1. : 0.);
      if (d > fs[f].max_abs) fs[f].max_abs = d;
      if (rel > fs[f].max_rel) fs[f].max_rel = rel;
      if (rel > 1e-4) fs[f].n_bad++;
    }
    const int ok = fs[f].n_bad == 0 && fs[f].n_nonfinite == 0;
    printf(
        "  %-28s n=%5d rms=%11.4e max|d|=%9.2e max rel=%9.2e bad=%d "
        "nonfinite=%d %s\n",
        fs[f].name, fs[f].n, rms, fs[f].max_abs, fs[f].max_rel, fs[f].n_bad,
        fs[f].n_nonfinite, ok ? "ok" : "FAIL");
    if (!ok) bad = 1;
    free(vg[f]);
    free(vr[f]);
  }
  nfs = 0;
  return bad;
}

static int compare(struct setup *s, int loop, const struct engine *e) {
  int bad = 0, tb_mismatch = 0, dead_touched = 0, n_live = 0, n_dead = 0;
  cap = s->n[0] + s->n[1];
  for (int k = 0; k < (s->self_only ? 1 : 2); k++)
    for (int i = 0; i < s->n[k]; i++) {
      const struct part *g = &s->gpu[k][i], *r = &s->ref[k][i];
      if (part_is_inhibited(g, e)) {
        n_dead++;
        /* An inhibited particle must not be touched at all. */
        if (memcmp(g, &s->pre[k][i], sizeof(struct part)) != 0) dead_touched++;
        continue;
      }
      n_live++;
      if (loop == 0) {
        add_value("rho", i, g->rho, r->rho);
        add_value("rho_dh", i, g->density.rho_dh, r->density.rho_dh);
        add_value("wcount", i, g->density.wcount, r->density.wcount);
        add_value("wcount_dh", i, g->density.wcount_dh, r->density.wcount_dh);
        add_value("rot_v[0]", i, g->density.rot_v[0], r->density.rot_v[0]);
        add_value("rot_v[1]", i, g->density.rot_v[1], r->density.rot_v[1]);
        add_value("rot_v[2]", i, g->density.rot_v[2], r->density.rot_v[2]);
        add_value("div_v", i, g->viscosity.div_v, r->viscosity.div_v);
#if defined(CHEMISTRY_EAGLE)
        static const char *en[9] = {
            "smoothed_Z[0]", "smoothed_Z[1]", "smoothed_Z[2]",
            "smoothed_Z[3]", "smoothed_Z[4]", "smoothed_Z[5]",
            "smoothed_Z[6]", "smoothed_Z[7]", "smoothed_Z[8]"};
        for (int el = 0; el < chemistry_element_count; el++)
          add_value(en[el], i,
                    g->chemistry_data.smoothed_metal_mass_fraction[el],
                    r->chemistry_data.smoothed_metal_mass_fraction[el]);
        add_value("smoothed_Z_total", i,
                  g->chemistry_data.smoothed_metal_mass_fraction_total,
                  r->chemistry_data.smoothed_metal_mass_fraction_total);
        add_value("smoothed_Fe_SNIa", i,
                  g->chemistry_data.smoothed_iron_mass_fraction_from_SNIa,
                  r->chemistry_data.smoothed_iron_mass_fraction_from_SNIa);
#endif
      } else if (loop == 1) {
        add_value("v_sig", i, g->viscosity.v_sig, r->viscosity.v_sig);
        add_value("laplace_u", i, g->diffusion.laplace_u,
                  r->diffusion.laplace_u);
        add_value("alpha_visc_max_ngb", i, g->force.alpha_visc_max_ngb,
                  r->force.alpha_visc_max_ngb);
      } else {
        add_value("a_hydro[0]", i, g->a_hydro[0], r->a_hydro[0]);
        add_value("a_hydro[1]", i, g->a_hydro[1], r->a_hydro[1]);
        add_value("a_hydro[2]", i, g->a_hydro[2], r->a_hydro[2]);
        add_value("u_dt", i, g->u_dt, r->u_dt);
        add_value("h_dt", i, g->force.h_dt, r->force.h_dt);
        if (g->limiter_data.min_ngb_time_bin !=
            r->limiter_data.min_ngb_time_bin) {
          if (tb_mismatch < 5)
            printf("  time-bin mismatch: cell %d part %d gpu=%d cpu=%d\n", k, i,
                   (int)g->limiter_data.min_ngb_time_bin,
                   (int)r->limiter_data.min_ngb_time_bin);
          tb_mismatch++;
        }
      }
    }
  bad |= finish_fields();
  if (loop == 2) {
    printf("  %-28s n=%5d mismatches=%d %s\n", "min_ngb_time_bin (exact)",
           n_live, tb_mismatch, tb_mismatch ? "FAIL" : "ok");
    if (tb_mismatch) bad = 1;
  }
  if (n_dead) {
    printf("  %-28s n=%5d modified=%d %s\n", "inhibited particles untouched",
           n_dead, dead_touched, dead_touched ? "FAIL" : "ok");
    if (dead_touched) bad = 1;
  }
  return bad;
}

/* A and B are the facing children of two adjacent split parents. All four
 * particles see each other. In each child one particle has grown to the
 * parent level since unskip. Run the production recursion on both self
 * tasks and the pair, then launch precisely the three leaves it returns.
 * The resulting sums must match the directed all-pairs reference. */
static int mixed_gather(struct engine *e) {
  struct setup s = {0};
  make_cells(&s, 2, 2, 0);
  struct cell *parent[2];
  for (int k = 0; k < 2; k++) {
    struct cell *child = s.c[k];
    parent[k] = xalloc(cell_align, sizeof(struct cell));
    parent[k]->split = 1;
    parent[k]->progeny[k ? 0 : 4] = child;
    child->parent = parent[k];
    child->depth = 1;
    for (int d = 0; d < 3; d++)
      parent[k]->loc[d] = child->loc[d] - (d == 0 && k == 0 ? 1. : 0.);

    for (struct cell *c = child; c != NULL; c = c->parent) {
      c->dmin = c == child ? 1.f : 2.f;
      for (int d = 0; d < 3; d++) c->width[d] = c->dmin;
      c->h_min_allowed = c->dmin * 0.5 * (1. / kernel_gamma);
      c->h_max_allowed = c->dmin * (1. / kernel_gamma);
      c->hydro.super = parent[k];
      c->hydro.parts = s.gpu[k];
      c->hydro.count = 2;
      c->hydro.ti_old_part = c->hydro.ti_end_min = e->ti_current;
      c->hydro.h_max_old = 0.375f;
      c->hydro.h_max_active = c->hydro.h_max = 0.75f;
      if (lock_init(&c->hydro.extra_sort_lock)) error("sort lock init");
    }
    for (int i = 0; i < 2; i++) {
      struct part *p = &s.gpu[k][i];
      p->x[0] = 4. + (k ? 1. : -1.) * (1 + 2 * i) / 16.;
      p->x[1] = 5.5;
      p->x[2] = 7.5;
      p->h = i == 0 ? 0.75f : 0.375f;
      p->time_bin = 1;
#ifdef SWIFT_DEBUG_CHECKS
      p->ti_drift = p->ti_kick = e->ti_current;
#endif
      cell_set_part_h_depth(p, child);
      if (p->depth_h != i) error("Unexpected mixed fixture depth");
#if defined(CHEMISTRY_EAGLE)
      /* One distinct element per source makes every directed contribution
       * separately observable in the density comparison. */
      memset(&p->chemistry_data, 0, sizeof(p->chemistry_data));
      p->chemistry_data.metal_mass_fraction[2 * k + i] = 1.f;
      p->chemistry_data.metal_mass_fraction_total = (float)k;
#endif
    }
  }

  struct runner r = {0};
  r.e = e;
  int bad = 0;
  for (int loop = 0; loop < 2; loop++) {
    const enum task_subtypes type =
        loop == 0 ? task_subtype_density : task_subtype_gradient;
    prepare(&s, loop);
    struct gpu_offload_data buf = {0};
    struct cell *ci[3], *cj[3];
    buf.md.params.leaf_buffer_size = 3;
    buf.md.ci_leaves = ci;
    buf.md.cj_leaves = cj;
    for (int k = 0; k < 2; k++)
      runner_doself_gpu_recurse(&r, &e->sched, &buf, parent[k], 0, 0, type);
    runner_dopair_gpu_recurse(&r, &e->sched, &buf, parent[0], parent[1], 0, 0,
                              type);
    /* gpu_path packs self A, self B and pair A-B in this order. */
    if (buf.md.task_n_leaves != 3 || ci[0] != s.c[0] || cj[0] != s.c[0] ||
        ci[1] != s.c[1] || cj[1] != s.c[1] || ci[2] != s.c[0] ||
        cj[2] != s.c[1])
      error("Unexpected leaves in mixed gather");
    gpu_path(&s, loop, e, 0, 0);
    reference(&s, loop, e);
    const int failed = compare(&s, loop, e);
    printf("RESULT mixed %s %s\n", loop ? "gradient" : "density",
           failed ? "FAIL" : "PASS");
    bad |= failed;
  }
  for (int k = 0; k < 2; k++) {
    for (struct cell *c = s.c[k]; c != NULL; c = c->parent) {
      cell_free_hydro_sorts(c);
      if (lock_destroy(&c->hydro.extra_sort_lock)) error("sort lock destroy");
    }
    free(parent[k]);
    free(s.c[k]);
    free(s.gpu[k]);
    free(s.pre[k]);
    free(s.ref[k]);
  }
  return bad;
}

static int run_scenario(const char *name, struct engine *e) {
  rng_state = 88172645463325252ULL;
  if (strcmp(name, "mixed") == 0) return mixed_gather(e);

  struct setup s;
  bzero(&s, sizeof(s));
  int dead = 0, hash = 0;
  if (strcmp(name, "base") == 0) {
    make_cells(&s, 150, 120, 0);
  } else if (strcmp(name, "asym") == 0) {
    make_cells(&s, 300, 40, 0);
  } else if (strcmp(name, "inhibited") == 0) {
    make_cells(&s, 150, 120, 0);
    dead = 1;
    const int idx[2][3] = {{3, 7, 77}, {5, 60, 119}};
    for (int k = 0; k < 2; k++)
      for (int q = 0; q < 3; q++) {
        struct part *p = &s.gpu[k][idx[k][q]];
        p->time_bin = time_bin_inhibited;
        p->mass *= 1000.f;
        p->u *= 1000.f;
        for (int d = 0; d < 3; d++) p->v[d] *= 100.f;
#if defined(CHEMISTRY_EAGLE)
        for (int el = 0; el < chemistry_element_count; el++)
          p->chemistry_data.metal_mass_fraction[el] = 0.9f;
        p->chemistry_data.metal_mass_fraction_total = 0.9f;
        p->chemistry_data.iron_mass_fraction_from_SNIa = 0.9f;
#endif
      }
  } else if (strcmp(name, "zero") == 0) {
    make_cells(&s, 150, 120, 0);
    for (int d = 0; d < 3; d++) {
      s.gpu[0][1].x[d] = s.gpu[0][0].x[d]; /* same cell */
      s.gpu[1][0].x[d] = s.gpu[0][2].x[d]; /* across the cell pair */
      s.gpu[1][9].x[d] = s.gpu[1][8].x[d]; /* same cell, second cell */
    }
  } else if (strcmp(name, "hash") == 0) {
    make_cells(&s, 50, 1, 1);
    hash = 1;
  } else if (strcmp(name, "crosslevel") == 0) {
    make_cells(&s, 400, 400, 0);
    for (int k = 0; k < 2; k++) {
      s.c[k]->depth = 1;
      for (int i = 0; i < s.n[k]; i++) {
        struct part *p = &s.gpu[k][i];
        if (i < 6) { /* particles of the cells' own level */
          p->h = rndf(0.30f, 0.45f);
          p->depth_h = 1;
        } else { /* small particles of a deeper level */
          p->h = rndf(0.06f, 0.10f);
          p->depth_h = 3;
        }
      }
    }
  } else {
    printf("unknown scenario %s\n", name);
    return 1;
  }

  /* Cell bounds as space_split() sets them (debug builds check
   * h < h_max_allowed on unpack), raised if a particle needs it. */
  for (int k = 0; k < 2; k++) {
    float hmax = 0.f;
    for (int i = 0; i < s.n[k]; i++) hmax = fmaxf(hmax, s.gpu[k][i].h);
    s.c[k]->dmin = (float)cell_L;
    s.c[k]->h_min_allowed = s.c[k]->dmin * 0.5 * (1. / kernel_gamma);
    s.c[k]->h_max_allowed =
        fmaxf(s.c[k]->dmin * (1. / kernel_gamma), 1.01f * hmax);
  }

  static const char *loops[3] = {"density", "gradient", "force"};
  int bad = 0;
  for (int loop = 0; loop < 3; loop++) {
    printf("SCENARIO %s LOOP %s (nA=%d nB=%d)\n", name, loops[loop], s.n[0],
           s.self_only ? 0 : s.n[1]);
    prepare(&s, loop);
    gpu_path(&s, loop, e, dead, hash);
    reference(&s, loop, e);
    const int b = compare(&s, loop, e);
    printf("RESULT %s %s %s\n", name, loops[loop], b ? "FAIL" : "PASS");
    bad |= b;
    if (loop == 2 && strcmp(name, "crosslevel") == 0) {
      /* Active particles the unpack depth filter would skip (depth_h
       * shallower than the cell): none may exist in a force leaf. */
      int below = 0, live = 0;
      for (int k = 0; k < 2; k++)
        for (int i = 0; i < s.n[k]; i++) {
          if (part_is_inhibited(&s.gpu[k][i], e)) continue;
          live++;
          if (s.gpu[k][i].depth_h < s.c[k]->depth) below++;
        }
      const int ok = (n_cross_gather > 0) && (below == 0);
      printf(
          "CROSSLEVEL live=%d below_cell_level=%d "
          "cross_level_gather_only_pairs=%lld %s\n",
          live, below, n_cross_gather, ok ? "ok" : "FAIL");
      if (!ok) {
        printf("RESULT %s crosslevel-conditions FAIL\n", name);
        bad = 1;
      }
    }
    if (loop == 2) n_cross_gather = 0;
  }
  return bad;
}

int main(int argc, char *argv[]) {

  /* Without a GPU there is nothing to test: exit code 77 tells the automake
   * test driver to report SKIP rather than FAIL. Any other CUDA error is a
   * hard error (99). */
  const int have_device = test_gpu_have_device();
  if (have_device == 0) {
    printf("No CUDA device available: test skipped.\n");
    return 77;
  }
  if (have_device < 0) return 99;

  /* The non-finite check must reject NaN and infinity. */
  volatile double zero = 0.;
  if (is_finite_bits(zero / zero) || is_finite_bits(1. / zero) ||
      !is_finite_bits(1.)) {
    printf("non-finite check does not work\n");
    return 99;
  }

  /* The production launch functions read the kernel tables from the device */
  if (gpu_upload_kernel_hydro_tables() != 0) {
    printf("Copying the kernel tables to the device failed.\n");
    return 99;
  }

  struct engine e;
  bzero(&e, sizeof(e));
  e.max_active_bin = num_time_bins;
  e.ti_current = 8;
  struct cosmology cosmo = {0};
  cosmo.a = cosmo_a;
  cosmo.H = cosmo_H;
  e.cosmology = &cosmo;
  struct space space = {0};
  for (int d = 0; d < 3; d++) space.dim[d] = 1000.;
  e.s = &space;

  size_t sz[6];
  test_gpu_hydro_sizes(sz);
  printf("kernel: %s\n", kernel_name);
  printf(
      "struct sizes [bytes]: send_d=%zu recv_d=%zu send_g=%zu recv_g=%zu "
      "send_f=%zu recv_f=%zu\n",
      sz[0], sz[1], sz[2], sz[3], sz[4], sz[5]);
#if defined(CHEMISTRY_EAGLE)
  printf("chemistry: EAGLE smoothing compiled in (%d sums per particle)\n",
         GPU_HYDRO_CHEM_COUNT);
#else
  printf("chemistry: none\n");
#endif

  const char *all[] = {"base", "asym",       "inhibited", "zero",
                       "hash", "crosslevel", "mixed"};
  int bad = 0;
  if (argc < 2 || strcmp(argv[1], "all") == 0) {
    for (size_t k = 0; k < sizeof(all) / sizeof(all[0]); k++)
      bad |= run_scenario(all[k], &e);
  } else {
    for (int k = 1; k < argc; k++) bad |= run_scenario(argv[k], &e);
  }
  printf(bad ? "TEST_GPU_HYDRO_PAIRS_FAILED\n"
             : "TEST_GPU_HYDRO_PAIRS_PASSED\n");
  return bad;
}
