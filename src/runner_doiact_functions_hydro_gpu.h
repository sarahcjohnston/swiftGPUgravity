/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2025 Abouzied M. A. Nasar (abouzied.nasar@manchester.ac.uk)
 *                    Mladen Ivkovic (mladen.ivkovic@durham.ac.uk)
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
#ifndef RUNNER_DOIACT_FUNCTIONS_HYDRO_GPU_H
#define RUNNER_DOIACT_FUNCTIONS_HYDRO_GPU_H

#ifdef __cplusplus
extern "C" {
#endif

#include "active.h"
#include "error.h"
#include "inline.h"
#include "minmax.h"
#include "runner.h"
#include "runner_gpu_pack_functions.h"
#include "scheduler.h"
#include "space_getsid.h"
#include "task.h"
#include "timers.h"

#include "cuda/cuda_config.h"
#include "cuda/gpu_launch.h"
#include "cuda/gpu_offload_data.h"

#include "gpu_mapping.h"

/**
 * @brief Check whether a hydro cell is active, including top-level cells.
 *
 * Compatibility helper for the GPU hydro implementation.
 */
static __attribute__((always_inline)) INLINE int
cell_is_active_hydro_inc_tops(const struct cell *c,
                              const struct engine *e) {

  return c->hydro.ti_end_min == e->ti_current;
}

/**
 * @brief Can active particles of cell c belong to the level of c (or above)?
 *
 * cell_set_part_h_depth() assigns a particle to the level of c when
 * h >= c->h_min_allowed, which is the same float as the h_max_allowed of the
 * progeny. The geometric recursion criteria (kernel_gamma * h_max against
 * 0.5 * dmin) are rounded differently, so on their own they can let the
 * recursion go below the level of a particle with h at the boundary; the
 * unpack (depth_h >= leaf depth) then drops it. This test uses the same bound
 * as the depth assignment.
 */
__attribute__((always_inline)) INLINE static int runner_gpu_level_has_parts(
    const struct cell *c) {
  return c->hydro.h_max_active >= c->h_min_allowed;
}

/**
 * @brief Does cell c currently hold active particles that cannot be treated
 * in its progeny, for a self interaction of the given (gather) subtype?
 *
 * The GPU gather recursion decides where to stop from the smoothing lengths
 * recorded at unskip time (h_max_old). The drift and the ghost can grow h
 * after that. This uses the same up-to-date criteria as the CPU recursion
 * (DOSUB_SELF1 for density and gradient, DOSUB_SELF2 for a type-2 gradient)
 * and the depth-assignment boundary (runner_gpu_level_has_parts()).
 */
__attribute__((always_inline)) INLINE static int
runner_gpu_level_has_large_parts_self(const struct cell *c,
                                      const enum task_subtypes subtype) {

  /* The force loop never gets here: its GPU leaves are chosen so that no
   * active particle belongs to a level above them
   * (runner_gpu_can_recurse_self). */
  if (subtype == task_subtype_force) {
    error("The GPU force loop has no CPU depth fallback.");
    return 0;
#if defined(EXTRA_HYDRO_LOOP_TYPE2)
  } else if (subtype == task_subtype_gradient) {
    return !cell_can_recurse_in_subself2_hydro_task(c) ||
           runner_gpu_level_has_parts(c);
#endif
  } else {
    return !cell_can_recurse_in_subself_hydro_task(c) ||
           runner_gpu_level_has_parts(c);
  }
}

/**
 * @brief Same as runner_gpu_level_has_large_parts_self() for a pair of cells
 * (DOSUB_PAIR1 for density and gradient, DOSUB_PAIR2 for force).
 */
__attribute__((always_inline)) INLINE static int
runner_gpu_level_has_large_parts_pair(const struct cell *ci,
                                      const struct cell *cj,
                                      const enum task_subtypes subtype) {

  /* The force loop never gets here: its GPU leaves are chosen so that no
   * active particle belongs to a level above them
   * (runner_gpu_can_recurse_pair). */
  if (subtype == task_subtype_force) {
    error("The GPU force loop has no CPU depth fallback.");
    return 0;
#if defined(EXTRA_HYDRO_LOOP_TYPE2)
  } else if (subtype == task_subtype_gradient) {
    return !cell_can_recurse_in_subpair2_hydro_task(ci) ||
           !cell_can_recurse_in_subpair2_hydro_task(cj) ||
           runner_gpu_level_has_parts(ci) || runner_gpu_level_has_parts(cj);
#endif
  } else {
    return !cell_can_recurse_in_subpair_hydro_task(ci) ||
           !cell_can_recurse_in_subpair_hydro_task(cj) ||
           runner_gpu_level_has_parts(ci) || runner_gpu_level_has_parts(cj);
  }
}

/**
 * @brief Largest smoothing length of the particles of c for the force
 * recursion: the largest of the value recorded at unskip time (h_max_old),
 * the current value for all particles (h_max) and for the active ones
 * (h_max_active). A particle whose h has shrunk since unskip, or a large
 * inactive neighbour, cannot let the recursion go further down than before.
 */
__attribute__((always_inline)) INLINE static float runner_gpu_force_h_max(
    const struct cell *c) {
  return max3(c->hydro.h_max_old, c->hydro.h_max, c->hydro.h_max_active);
}

/**
 * @brief Kernel support plus drift of the particles of c for the force
 * recursion of a pair (runner_gpu_force_h_max() and the larger of
 * dx_max_part_old and dx_max_part).
 */
__attribute__((always_inline)) INLINE static float runner_gpu_force_reach(
    const struct cell *c) {
  return kernel_gamma * runner_gpu_force_h_max(c) +
         max(c->hydro.dx_max_part_old, c->hydro.dx_max_part);
}

/**
 * @brief Has an active particle of the task cell c grown beyond c?
 *
 * Such a particle has depth_h < c->depth. The GPU unpack only keeps
 * particles with depth_h >= leaf depth, so it would get no contribution
 * from the task. The CPU keeps it when it treats c as a leaf (DOSUB_SELF*
 * and DOSUB_PAIR* start with below_h_max = 0), and drops it, like the GPU,
 * when it has to recurse below c. Running the task on the CPU gives the CPU
 * result in both cases. Top-level cells are excluded (depth_h >= 0).
 */
__attribute__((always_inline)) INLINE static int runner_gpu_task_cell_outgrown(
    const struct cell *c) {
  return c->depth > 0 && c->hydro.h_max_active >= c->h_max_allowed;
}

/**
 * @brief Can the hydro task t be offloaded to the GPU? Tasks whose cells
 * hold active particles that have grown beyond them run on the CPU
 * (runner_gpu_task_cell_outgrown()).
 */
__attribute__((always_inline)) INLINE static int
runner_gpu_can_offload_hydro_task(const struct task *t) {
  if (t->ci != NULL && runner_gpu_task_cell_outgrown(t->ci)) return 0;
  if (t->cj != NULL && runner_gpu_task_cell_outgrown(t->cj)) return 0;
  return 1;
}

/**
 * @brief Can the GPU recursion go below cell c for a self interaction?
 *
 * Density and gradient (gather loops): the smoothing lengths recorded at
 * unskip time, as before; particles that have grown since are treated by
 * the CPU depth fallback.
 *
 * Force (symmetric loop, r < max(H_i, H_j)): the largest of the smoothing
 * lengths recorded at unskip time (the criterion used before), the current
 * ones of all particles and those of the active particles
 * (runner_gpu_force_h_max()), and no active particle may belong to this level
 * (runner_gpu_level_has_parts()). The GPU therefore never goes below a level
 * where either the previous GPU criterion or the CPU criterion (DOSUB_SELF2)
 * stops, and force needs no CPU depth fallback. This does not address
 * interactions the child-pair stencil of a pair does not visit; see
 * runner_gpu_can_recurse_pair().
 */
__attribute__((always_inline)) INLINE static int runner_gpu_can_recurse_self(
    const struct cell *c, const enum task_subtypes subtype) {

  if (subtype == task_subtype_force)
    return c->split &&
           (kernel_gamma * runner_gpu_force_h_max(c) < 0.5f * c->dmin) &&
           !runner_gpu_level_has_parts(c);
  return cell_can_recurse_in_self_hydro_task(c);
}

/**
 * @brief Same as runner_gpu_can_recurse_self() for a pair of cells.
 *
 * Force: for both cells, the largest smoothing length as for a self
 * interaction plus the larger of the drift recorded at unskip time and the
 * current one, against half the cell size (the form of the per-cell
 * criterion DOSUB_PAIR2 uses). Like the CPU criterion, this is checked per
 * cell: a particle of one cell that drifts towards a large particle of the
 * other can reach it from a child pair the stencil does not visit. This
 * case is shared with the CPU recursion and not addressed here.
 */
__attribute__((always_inline)) INLINE static int runner_gpu_can_recurse_pair(
    const struct cell *ci, const struct cell *cj,
    const enum task_subtypes subtype) {

  if (subtype == task_subtype_force)
    return ci->split && cj->split &&
           (runner_gpu_force_reach(ci) < 0.5f * ci->dmin) &&
           (runner_gpu_force_reach(cj) < 0.5f * cj->dmin) &&
           !runner_gpu_level_has_parts(ci) && !runner_gpu_level_has_parts(cj);
  return cell_can_recurse_in_pair_hydro_task(ci) &&
         cell_can_recurse_in_pair_hydro_task(cj);
}

/**
 * @brief CPU treatment, at the level of cell c, of the active particles whose
 * smoothing length belongs to this level (h in [dmin/2, dmin) / kernel_gamma).
 *
 * These are exactly the particles the GPU path cannot treat in the leaves
 * below c: the GPU unpack only keeps particles with depth_h >= leaf depth.
 * This is the call DOSUB_SELF makes at such a level on the CPU
 * (limit_min_h = limit_max_h = 1), so only particles with
 * depth_h == c->depth are updated and nothing is counted twice.
 *
 * Must be called with the task's cell locks held: c is the task's cell or
 * one of its descendants.
 */
static void runner_gpu_cpu_level_self(struct runner *r, struct cell *c,
                                      const enum task_subtypes subtype) {

  if (subtype == task_subtype_density) {
    runner_doself1_branch_density(r, c, /*limit_h_min=*/1, /*limit_h_max=*/1);
#ifdef EXTRA_HYDRO_LOOP
  } else if (subtype == task_subtype_gradient) {
#ifdef EXTRA_HYDRO_LOOP_TYPE2
    runner_doself2_branch_gradient(r, c, /*limit_h_min=*/1, /*limit_h_max=*/1);
#else
    runner_doself1_branch_gradient(r, c, /*limit_h_min=*/1, /*limit_h_max=*/1);
#endif
#endif
  } else {
    error("Invalid hydro GPU subtype %s.", subtaskID_names[subtype]);
  }
}

/**
 * @brief Same as runner_gpu_cpu_level_self() for a pair of cells at the same
 * level. ci and cj must already be ordered by space_getsid_and_swap_cells().
 *
 * As in DOSUB_PAIR, the cells are sorted first if needed: since h_max has
 * changed we may not have sorted at this level.
 */
static void runner_gpu_cpu_level_pair(struct runner *r, struct cell *ci,
                                      struct cell *cj, const int sid,
                                      const enum task_subtypes subtype) {

  if (!(ci->hydro.sorted & (1 << sid)) ||
      ci->hydro.dx_max_sort_old > ci->dmin * space_maxreldx) {
    runner_do_hydro_sort(r, ci, (1 << sid), /*cleanup=*/0, /*lock=*/1,
                         /*rt_request=*/0, /*clock=*/0);
  }
  if (!(cj->hydro.sorted & (1 << sid)) ||
      cj->hydro.dx_max_sort_old > cj->dmin * space_maxreldx) {
    runner_do_hydro_sort(r, cj, (1 << sid), /*cleanup=*/0, /*lock=*/1,
                         /*rt_request=*/0, /*clock=*/0);
  }

  if (subtype == task_subtype_density) {
    runner_dopair1_branch_density(r, ci, cj, /*limit_h_min=*/1,
                                  /*limit_h_max=*/1);
#ifdef EXTRA_HYDRO_LOOP
  } else if (subtype == task_subtype_gradient) {
#ifdef EXTRA_HYDRO_LOOP_TYPE2
    runner_dopair2_branch_gradient(r, ci, cj, /*limit_h_min=*/1,
                                   /*limit_h_max=*/1);
#else
    runner_dopair1_branch_gradient(r, ci, cj, /*limit_h_min=*/1,
                                   /*limit_h_max=*/1);
#endif
#endif
  } else {
    error("Invalid hydro GPU subtype %s.", subtaskID_names[subtype]);
  }
}

/**
 * @brief recurse into a pair of cells and recusrively identify all cell-cell
 * interactions.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the first #cell to be interacted recursively
 * @param cj the second #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_dopair_gpu_recurse(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, struct cell *cj,
                                      const int depth, const char timer,
                                      const enum task_subtypes subtype) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro(ci, e) && !cell_is_active_hydro(cj, e)) return;
  if (ci->hydro.count == 0 || cj->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Arrays for leaf cells */
  struct cell **ci_leaves = md->ci_leaves;
  struct cell **cj_leaves = md->cj_leaves;

  /* Get the type of pair and flip ci/cj if needed. */
  double shift[3];
  const int sid = space_getsid_and_swap_cells(e->s, &ci, &cj, shift);

  /* Recurse? */
  if (runner_gpu_can_recurse_pair(ci, cj, subtype)) {

    /* We go deeper because the smoothing lengths recorded at unskip time
     * fit the progeny. If some particles have grown since and no longer fit,
     * the GPU leaves below will not update them: treat them here on the CPU,
     * as DOSUB_PAIR does at such a level. */
    if (subtype != task_subtype_force &&
        runner_gpu_level_has_large_parts_pair(ci, cj, subtype))
      runner_gpu_cpu_level_pair((struct runner *)r, ci, cj, sid, subtype);

    struct cell_split_pair *csp = &cell_split_pairs[sid];

    for (int k = 0; k < csp->count; k++) {
      const int pid = csp->pairs[k].pid;
      const int pjd = csp->pairs[k].pjd;
      if (ci->progeny[pid] != NULL && cj->progeny[pjd] != NULL) {
        runner_dopair_gpu_recurse(r, s, buf, ci->progeny[pid], cj->progeny[pjd],
                                  depth + 1, /*timer=*/0, subtype);
      }
    }
  } else {

    /* At this point, we found leaves with work to do. Add them to list. */
    /* Note: We leave md->n_leaves unmodified during the recursion. So the
     * correct cell index will be md->n_leaves + how many new leaf cells we've
     * found for this task's recursion, which is stored in md->task_n_leaves. */
    const int ind = md->n_leaves + md->task_n_leaves;

    if (ind >= md->params.leaf_buffer_size) {
      error(
          "Found more leaf cells (%d) than expected (%d), depth=%i;\n"
          "Increase array size through Scheduler:gpu_recursion_max_depth",
          ind, md->params.leaf_buffer_size, depth);
    }

    ci_leaves[ind] = ci;
    cj_leaves[ind] = cj;

    /* Increment the counter. */
    md->task_n_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_pair_recurse);
}

/**
 * @brief recurse into a cell and recursively identify all leaf cell
 * interactions needed in this step.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_doself_gpu_recurse(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, const int depth,
                                      const char timer,
                                      const enum task_subtypes subtype) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro(ci, e)) return;
  if (ci->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Arrays for leaf cells */
  struct cell **ci_leaves = md->ci_leaves;
  struct cell **cj_leaves = md->cj_leaves;

  /* Recurse? */
  if (runner_gpu_can_recurse_self(ci, subtype)) {

    /* We go deeper because the smoothing lengths recorded at unskip time
     * fit the progeny. If some particles have grown since and no longer fit,
     * the GPU leaves below will not update them: treat them here on the CPU,
     * as DOSUB_SELF does at such a level. */
    if (subtype != task_subtype_force &&
        runner_gpu_level_has_large_parts_self(ci, subtype))
      runner_gpu_cpu_level_self((struct runner *)r, ci, subtype);

    for (int k = 0; k < 8; k++) {
      if (ci->progeny[k] != NULL) {
        runner_doself_gpu_recurse(r, s, buf, ci->progeny[k], depth + 1,
                                  /*timer=*/0, subtype);
        for (int j = k + 1; j < 8; j++) {
          if (ci->progeny[j] != NULL) {
            runner_dopair_gpu_recurse(r, s, buf, ci->progeny[k], ci->progeny[j],
                                      depth + 1, /*timer=*/0, subtype);
          }
        }
      }
    }

  } else {

    /* At this point, we found a leaf with work to do. Add it to list. */
    /* Note: We leave md->n_leaves unmodified during the recursion. So the
     * correct cell index will be md->n_leaves + how many new leaf cells we've
     * found for this task's recursion, which is stored in md->task_n_leaves. */
    const int ind = md->n_leaves + md->task_n_leaves;

    if (ind >= md->params.leaf_buffer_size) {
      error(
          "Found more leaf cells (%d) than expected (%d), depth=%i;\n"
          "Increase array size through Scheduler:gpu_recursion_max_depth",
          ind, md->params.leaf_buffer_size, depth);
    }

    /* Not a typo: Store same cell in ci and cj leaf arrays */
    ci_leaves[ind] = ci;
    cj_leaves[ind] = ci;

    /* Increment the counter. */
    md->task_n_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_self_recurse);
}

/**
 * @brief recurse into a pair of cells found from self recursion and count
 * the number of cell-cell interactions needed for self tasks in this step.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the first #cell to be interacted recursively
 * @param cj the second #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_pair_recurse_and_test_active(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, struct cell *cj,
                                      const int depth, const char timer) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro(ci, e) && !cell_is_active_hydro(cj, e)) return;
  if (ci->hydro.count == 0 || cj->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Get the type of pair and flip ci/cj if needed. */
  double shift[3];
  const int sid = space_getsid_and_swap_cells(e->s, &ci, &cj, shift);

  /* Recurse? */
  if (cell_can_recurse_in_pair_hydro_task(ci) &&
      cell_can_recurse_in_pair_hydro_task(cj)) {

    struct cell_split_pair *csp = &cell_split_pairs[sid];

    for (int k = 0; k < csp->count; k++) {
      const int pid = csp->pairs[k].pid;
      const int pjd = csp->pairs[k].pjd;
      if (ci->progeny[pid] != NULL && cj->progeny[pjd] != NULL) {
        runner_pair_recurse_and_test_active(r, s, buf, ci->progeny[pid], cj->progeny[pjd],
                                  depth + 1, /*timer=*/0);
      }
    }
  } else {

    /* At this point, we found leaves with work to do. Add them to list. */
    /* Note: We leave md->n_leaves unmodified during the recursion. So the
     * correct cell index will be md->n_leaves + how many new leaf cells we've
     * found for this task's recursion, which is stored in md->task_n_leaves. */
    /* Increment the counter. */
    md->n_active_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_pair_recurse);
}

/**
 * @brief recurse into a cell and recursively identify how many leaf cell
 * interactions needed in this step.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param buf the data buffers
 * @param ci the #cell to be interacted recursively
 * @param depth current recursion depth
 * @param timer are we timing this?
 */
static void runner_self_recurse_and_test_active(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      struct cell *ci, const int depth,
                                      const char timer) {

  /* Note: Can't inline a recursive function... */

  TIMER_TIC;

  /* Should we even bother? */
  const struct engine *e = r->e;
  if (!cell_is_active_hydro_inc_tops(ci, e)) return;
  if (ci->hydro.count == 0) return;

  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;

  /* Recurse? */
  if (cell_can_recurse_in_self_hydro_task(ci)) {

    for (int k = 0; k < 8; k++) {
      if (ci->progeny[k] != NULL) {
        runner_self_recurse_and_test_active(r, s, buf, ci->progeny[k], depth + 1,
                                  /*timer=*/0);
        for (int j = k + 1; j < 8; j++) {
          if (ci->progeny[j] != NULL) {
            runner_pair_recurse_and_test_active(r, s, buf, ci->progeny[k], ci->progeny[j],
                                      depth + 1, /*timer=*/0);
          }
        }
      }
    }

  } else {

    /* Increment the counter. */
    md->n_active_leaves++;
  }

  if (timer) TIMER_TOC(timer_gpu_self_recurse);
}

/**
 * @brief Decide if we will offload this time step.
 * Recurse through all local top level cells and see if we
 * have enough leaf level computations to offload.
 *
 * @param r The #runner
 * @param s The #scheduler
 * @param e The #engine
 * @param buf the data buffers
 * @param timer are we timing this?
 */
__attribute__((always_inline)) INLINE static int runner_GPU_offload_switch(const struct runner *r,
                                      const struct scheduler *s,
									  struct engine *e,
                                      struct gpu_offload_data *restrict buf,
                                      const char timer) {

//  TIMER_TIC;

  buf->md.n_active_leaves = 0;
  /*TODO: Need to time this separately to ensure we are not wasting too much time here*/
  for(int i = 0; i < e->s->nr_local_cells; i++){
    runner_self_recurse_and_test_active(
        r, s, buf, &e->s->cells_top[e->s->local_cells_top[i]], /*depth=*/0,
        /*timer=*/1);
  }
  /* We want to have at least one full pack of leaf computations per thread
   * If we do not have enough run on the CPU.
   * TODO: Need to check that this is a good estimate*/
  return buf->md.n_active_leaves > r->gpu.hydro.params.pack_size * e->nr_threads;

//  if (timer) TIMER_TOC(timer_gpu_self_recurse);

}
/*TODO: Move all hash_table code into hash_cell_pointers.c or something*/
/* Simple hash function for pointers */
__attribute__((always_inline)) INLINE static int hash_func(const struct cell *ptr, const int hash_size) {
    return ((uintptr_t)ptr) % hash_size;
}

/* Insert into hash table. No need for probing as we will
 * only store one cell in each index of hash table*/
__attribute__((always_inline)) INLINE static void hash_insert(const struct cell *restrict c, const int unique_count, const int h_id, struct hash_entry * ht) {
    ht[h_id].c = (struct cell*)c;
    /*This is where the cell will be located in the unique_cells array*/
    ht[h_id].index = unique_count;
    ht[h_id].occupied = 1;
}

/* Lookup in hash table */
__attribute__((always_inline)) INLINE static void hash_lookup_and_pack(const struct cell *restrict c, const int hash_size,
        struct hash_entry *restrict ht, struct gpu_offload_data *restrict buf, const int ij,
        const enum task_subtypes task_subtype) {

  /*Get the hash using the cell's pointer address*/
  struct gpu_pack_metadata *md = &buf->md;
  int h_id = hash_func(c, hash_size);
  int start = h_id;
  const int n_leaves_packed = md->n_leaves_packed;
  int unique_count = md->n_unique;
  /*Do a linear probe of hash table
   * TODO: If this becomes a large overhead look into
   * optimising the hashing*/
  while(ht[h_id].occupied){
    /*If we already have a cell hashed to h_id.
     * Return it's index in the array of
     * unique cells*/
    if (ht[h_id].c == c){
      /*We found this cell's hash value exists -> Not unique.
       * The hash_lookup returns it's position in the sorted list
       * (not in the hash table)*/
      /*Check if this is ci*/
      if(ij == 0){
        md->my_index[n_leaves_packed].x = ht[h_id].index;
      }
      /*cell is cj*/
      else{
        md->my_index[n_leaves_packed].y = ht[h_id].index;
      }
      return;
    }
    //Add one to the cells pointer after converting to int and hash again
    h_id = (h_id + 1) % hash_size;
    if(h_id == start)
        error("hash table full");
  }
  if(h_id > hash_size)
      error("Ran over hash table");
     
  if (unique_count >= 2 * md->params.leaf_buffer_size) {
  error(
      "GPU hydro unique-cell buffer overflow: "
      "unique_count=%d capacity=%d "
      "n_leaves_packed=%d",
      unique_count,
      2 * md->params.leaf_buffer_size,
      md->n_leaves_packed);
}

  /*unique_cells is different from hash table.
   * This is just an array to keep track of
   * unique cells. Used for debugging but no longer necessary
   * TODO: Remove unique_cells if no longer needed*/
  md->unique_cells[unique_count] = (struct cell *)c;
  md->hash_table.count++;
  int c_count = c->hydro.count;
  /*Store where ci starts*/
  md->unique_start_end[unique_count].x = md->count_parts_unique;
  /*Store where ci ends*/
  md->unique_start_end[unique_count].y = md->count_parts_unique + c_count + 1;

  if(ij == 0){ /*This is ci and it is unique*/
    /*This cell has not been found yet.
     * Add to unique_cells and store it's index ascending
     * from index where we last inserted a unique cell*/
    md->my_index[n_leaves_packed].x = unique_count;
    /*Now pack the particles since this cell is unique*/
    if(task_subtype == task_subtype_density)
      gpu_pack_part_density(c, buf->parts_send_d, md->count_parts_unique);
    else if(task_subtype == task_subtype_gradient)
      gpu_pack_part_gradient(c, buf->parts_send_g, md->count_parts_unique);
    else if(task_subtype == task_subtype_force)
      gpu_pack_part_force(c, buf->parts_send_f, md->count_parts_unique);
    /*Add one as we have packed the cells position in index count_parts_unique + cii_count*/
    md->count_parts_unique += c_count + 1;
  }
  else{ /*This is cj and it is unique*/
    /*This cell has not been found yet.
     * Add to unique_cells and store it's index ascending
     * from index where we last inserted a unique cell*/
    md->my_index[n_leaves_packed].y = unique_count;
    /*Now pack the particles since this cell is unique*/
    if(task_subtype == task_subtype_density)
      gpu_pack_part_density(c, buf->parts_send_d, md->count_parts_unique);
    else if(task_subtype == task_subtype_gradient)
      gpu_pack_part_gradient(c, buf->parts_send_g, md->count_parts_unique);
    else if(task_subtype == task_subtype_force)
      gpu_pack_part_force(c, buf->parts_send_f, md->count_parts_unique);
    /*Add one as we have packed the cells position in index count_parts_unique + cii_count*/
    md->count_parts_unique += c_count + 1;
  }

  /*Store pointers for this unique cell, update it's unique index in array of unique cells*/
  hash_insert(c, unique_count, h_id, ht);
  md->n_unique++;

}

__attribute__((always_inline)) INLINE static void pack_cell_particles_in_unique_list(const struct runner *r,
                                      const struct scheduler *s,
                                      struct gpu_offload_data *restrict buf,
                                      const char timer, const struct task * t, const struct cell *restrict cii,
                                      const struct cell *restrict cjj, const enum task_subtypes task_subtype) {

#ifdef SWIFT_DEBUG_CHECKS
  if (cii == NULL) error("Got NULL cell ci?");
  if (cjj == NULL) error("Got NULL cell cj?");
#endif
  /* Grab some handles. */
  /* packing data and metadata */
  struct gpu_pack_metadata *md = &buf->md;
  const struct gpu_md *gpu_md = &buf->gpu_md;
  const int cii_count = cii->hydro.count;
  const int cjj_count = cjj->hydro.count;

#ifdef SWIFT_DEBUG_CHECKS
  /* Anything to do here? */
  if (cii_count == 0 || cjj_count == 0)
    error("Empty cells should've been excluded during the recursion.");
#endif

  /* Get how many particles we've packed until now */
  int pack_ind = md->count_parts_unique;

  int last_ind = pack_ind + cii_count;
  if (cii != cjj) last_ind += cjj_count + 1; /* packing pair interaction */ //MYCOMMENT
  if (last_ind >= md->params.part_buffer_size) {
    error(
      "Exceeded hydro GPU particle buffer: "
      "need=%d capacity=%ld pack_ind=%d counts=%d,%d",
      last_ind,
      md->params.part_buffer_size,
      pack_ind,
      cii_count,
      cjj_count);
  }
  /*Figure out where cells start for controlling GPU computations*/
  /*How many blocks have we packed so far?
   * Each cell is split into count/BS chunks so that
   * multiple cuda blocks work on particles in each cell if cell is big enough*/
  const int n_blocks_packed = md->n_blocks_packed;
  /*How many blocks will the current cell be split into*/
//  int n_blocks_current;
//  if(cii == cjj){
//	  n_blocks_current = (cii_count + GPU_THREAD_BLOCK_SIZE - 1)/GPU_THREAD_BLOCK_SIZE;
//  }else{/*This is a pair task need to take the max count of ci and cj*/
	int n_blocks_current = (max(cii_count, cjj_count) + GPU_THREAD_BLOCK_SIZE - 1)/GPU_THREAD_BLOCK_SIZE;
//  }

  const int block_capacity =
    md->params.cuda_blockid_buffer_size;

/* Check BEFORE writing to the array. */
if (n_blocks_packed + n_blocks_current > block_capacity) {
  error(
      "GPU hydro block_leaf_id overflow: "
      "packed=%d current=%d capacity=%d "
      "leaf=%d counts=%d,%d",
      n_blocks_packed,
      n_blocks_current,
      block_capacity,
      md->n_leaves_packed,
      cii_count,
      cjj_count);
}

for (int b = 0; b < n_blocks_current; b++) {

  const int ind = n_blocks_packed + b;

  gpu_md->block_leaf_id[ind].x =
      md->n_leaves_packed;

  gpu_md->block_leaf_id[ind].y =
      n_blocks_packed;
}

md->n_blocks_packed += n_blocks_current;

  /*Get a pointer to the full hash table and it's size
   * TODO: Make this a dynamically sized hash table
   * to use load factor to resize so that it is only ever 50% full*/
  struct hash_entry * ht = md->hash_table.entry;
  const int hash_size = md->hash_size;

  /*Check if ci has already been found.
   * If so, return where it's unique copy
   * is found in the hash table
   * Otherwise, add cell to hash table*/
  /*Flag that we're testing ci*/
  int ij = 0;
  hash_lookup_and_pack(cii, hash_size, ht, buf, ij, task_subtype);
  /*Same for cj. For self tasks this will point to ci's location*/
  /*Flag that we're testing cj*/
  ij = 1;
  hash_lookup_and_pack(cjj, hash_size, ht, buf, ij, task_subtype);

  /* Now finish up bookkeeping*/
  /* Update incremented pack length accordingly */
  if (cii == cjj) {
	  /* We packed a self interaction */
	  md->count_parts += cii_count;
  } else {
	  /* We packed a pair interaction */
	  md->count_parts += cii_count + cjj_count;
  }
  /* Record that we have now packed a new leaf cell (pair) & increment number
   * of leaf cells to offload */
  md->n_leaves_packed++;

}

/**
 * @brief Generic function to launch GPU computations: Copies CPU buffer data
 * asynchronously over to the GPU, calls the solver, then copies data back.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 * @param task_subtype the current task's subtype
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    GPUStream *stream, const float d_a, const float d_H,
    const enum task_subtypes task_subtype) {

  /* Grab handles */
  struct gpu_pack_metadata *md = &buf->md;

  /* How many leaves have we packed? */
  const int leaves_packed = md->n_leaves_packed;

  /*Send to GPU to have an idea of space size for periodics*/
  double3 space_dim;
  space_dim.x = r->e->s->dim[0];
  space_dim.y = r->e->s->dim[1];
  space_dim.z = r->e->s->dim[2];

  /*Grab a pointer to GPU destined metadata*/
  const struct gpu_md *gpu_md = &buf->gpu_md;

  const int tester_param = md->params.tester_param;

  /* initialise to just some meaningless value to silence the compiler */
  GPUError cu_error = GPUSuccess;

  /*Copy the tasks' metadata to the GPU. Send it using stream[0] for now. N.B. this is not default stream ;).
   * TODO: Make this one asynchronous copy via events to stop kernel launch before this happens
   * NOTE: This could be removed outside conditionals since it's name, type and size are the same
   *  for all task subtypes*/
  cu_error =
      GPUMemcpyAsync(&buf->gpu_md.d_cell_i_j_start_end[0],
          &buf->gpu_md.cell_i_j_start_end[0],
          leaves_packed * sizeof(int4),
          GPUMemcpyHostToDevice, stream[0]);

  /*Copy the metadata to GPU telling each cuda block what sections of the unique particle data to work on.*/
  cu_error =
      GPUMemcpyAsync(&buf->gpu_md.d_block_leaf_id[0],
          &buf->gpu_md.block_leaf_id[0],
          md->n_blocks_packed * sizeof(int2),
          GPUMemcpyHostToDevice, stream[0]);

  /*Get the number of cuda blocks we need to launch. No need for calculation here as
   * this is calculated while we pack*/
  const int n_blocks = md->n_blocks_packed;

  /*TODO: Refactor this if at all possible*/
  if (task_subtype == task_subtype_density){

    /*"What's gone and what's past help. Should be past grief"
     *Re-set sums to zero on GPU before launching kernel*/
    cu_error =
        GPUMemsetAsync(&buf->d_parts_recv_d[0],
        0, md->count_parts_unique * sizeof(struct gpu_part_recv_d),
        stream[0]);

    if (cu_error != GPUSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "GPU memset: GPU error '%s' for task_subtype %s: cpuid=%i ",
          GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }

    /*"Give to a gracious message a host of tongues"
     * Copy the unique particle data to the GPU*/
    cu_error =
        GPUMemcpyAsync(&buf->d_parts_send_d[0],
            &buf->parts_send_d[0],
            md->count_parts_unique * sizeof(struct gpu_part_send_d),
            GPUMemcpyHostToDevice, stream[0]);

    if (cu_error != GPUSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "H2D memcpy: GPU error '%s' for task_subtype %s: cpuid=%i ",
          GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }

    /*"Once more unto the breach dear friends, once more!"
     *Issue instruction to launch GPU computations*/
    gpu_launch_density(buf->d_parts_send_d, buf->d_parts_recv_d, d_a, d_H,
        n_blocks,
        gpu_md->d_cell_i_j_start_end,
        gpu_md->d_block_leaf_id, space_dim, stream[0], tester_param);

    /*"The wheel is come full circle; I am here"
     *  Results are ready to copy back to CPU BUFFERS */
    cu_error =
        GPUMemcpyAsync(&buf->parts_recv_d[0],
            &buf->d_parts_recv_d[0],
            md->count_parts_unique * sizeof(struct gpu_part_recv_d),
            GPUMemcpyDeviceToHost, stream[0]);
  }
  else if (task_subtype == task_subtype_gradient){

    /*"What's gone and what's past help. Should be past grief"
     *Re-set sums to zero on GPU before launching kernel*/
    cu_error =
        GPUMemsetAsync(&buf->d_parts_recv_g[0],
        0, md->count_parts_unique * sizeof(struct gpu_part_recv_g),
        stream[0]);
    if (cu_error != GPUSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "CUDA memset: CUDA error '%s' for task_subtype %s: cpuid=%i ",
          GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }
      /*"Give to a gracious message a host of tongues"
       * Copy the unique particle data to the GPU*/
      cu_error =
          GPUMemcpyAsync(&buf->d_parts_send_g[0],
            &buf->parts_send_g[0],
            md->count_parts_unique * sizeof(struct gpu_part_send_g),
            GPUMemcpyHostToDevice, stream[0]);

      if (cu_error != GPUSuccess) {
        /* If we're here, assume something's messed up with our code, not with
         * CUDA. */
        error(
            "H2D memcpy pair: CUDA error '%s' for task_subtype %s: cpuid=%i ",
            GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
      }

      /*"Once more unto the breach dear friends, once more!"
       *Issue instruction to launch GPU computations*/
      gpu_launch_gradient(buf->d_parts_send_g, buf->d_parts_recv_g, d_a, d_H,
              n_blocks,
              gpu_md->d_cell_i_j_start_end,
              gpu_md->d_block_leaf_id, space_dim, stream[0], tester_param);

      /*"The wheel is come full circle; I am here"
       *  Results are ready to copy back to CPU BUFFERS */
      cu_error =
          GPUMemcpyAsync(&buf->parts_recv_g[0],
                          &buf->d_parts_recv_g[0],
                          md->count_parts_unique * sizeof(struct gpu_part_recv_g),
                          GPUMemcpyDeviceToHost, stream[0]);

  }
  else if (task_subtype == task_subtype_force){

    /*What's gone and what's past help. Should be past grief
     *Re-set sums to zero on GPU before launching kernel*/
    cu_error =
        GPUMemsetAsync(&buf->d_parts_recv_f[0],
        0, md->count_parts_unique * sizeof(struct gpu_part_recv_f),
        stream[0]);
    if (cu_error != GPUSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "GPU memset: GPU error '%s' for task_subtype %s: cpuid=%i ",
          GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }
    
    #ifdef WITH_HIP
for (int u = 0; u < md->n_unique; ++u) {

    const int start = md->unique_start_end[u].x;
    const int end = md->unique_start_end[u].y;

    /* The last entry is the cell-position marker. */
    for (int k = start; k < end - 1; ++k) {

        const struct gpu_part_data_f *p =
            &buf->parts_send_f[k].p_data;

        /* Only inhibited particles may carry the h = 0 sentinel. */
        if (p->timebin_minngbtimebin.x == time_bin_inhibited) continue;

        if (!(p->z_h.y > 0.0) ||
            !(p->vx_m.w > 0.f) ||
            !(p->u_rho_f_p.y > 0.f)) {

            error(
                "BAD FORCE PACKING: "
                "cell=%d index=%d range=[%d,%d) "
                "h=%e mass=%e rho=%e",
                u, k, start, end,
                p->z_h.y,
                p->vx_m.w,
                p->u_rho_f_p.y);
        }
    }
}
#endif

    /*"Give to a gracious message a host of tongues"
     *Copy the unique particle data to the GPU*/
    cu_error =
        GPUMemcpyAsync(&buf->d_parts_send_f[0],
            &buf->parts_send_f[0],
            md->count_parts_unique * sizeof(struct gpu_part_send_f),
            GPUMemcpyHostToDevice, stream[0]);

    if (cu_error != GPUSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * GPU. */
      error(
          "H2D memcpy pair: GPU error '%s' for task_subtype %s: cpuid=%i ",
          GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }

    /*"Once more unto the breach dear friends, once more!"
     *Issue instruction to launch GPU computations*/
    gpu_launch_force(buf->d_parts_send_f, buf->d_parts_recv_f, d_a, d_H,
        n_blocks,
        gpu_md->d_cell_i_j_start_end,
        gpu_md->d_block_leaf_id, space_dim, stream[0], tester_param);

    /*"The wheel is come full circle; I am here."
     * Copy results back to CPU BUFFERS */
    cu_error =
        GPUMemcpyAsync(&buf->parts_recv_f[0],
            &buf->d_parts_recv_f[0],
            md->count_parts_unique * sizeof(struct gpu_part_recv_f),
            GPUMemcpyDeviceToHost, stream[0]);
    if (cu_error != GPUSuccess) {
      /* If we're here, assume something's messed up with our code, not with
       * CUDA. */
      error(
          "D2H memcpy: GPU error '%s' for task_subtype %s: cpuid=%i ",
          GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
    }
  }
#ifdef SWIFT_DEBUG_CHECKS
  else {
    error("Unknown GPU task subtype %s", subtaskID_names[task_subtype]);
  }
#endif
  /*"All things are ready, if our mind be so..."
   * Make sure CPU has synchronised with GPU before moving on*/
  cu_error =
      GPUStreamSynchronize(stream[0]);

  if (cu_error != GPUSuccess) {
    /* If we're here, assume something's messed up with our code, not with
     * CUDA. */
    error(
        "Stream synchronize: CUDA error '%s' for task_subtype %s: cpuid=%i ",
        GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid);
  }

  /*Check to see if the kernel returned any errors.
   * If we get here without crashing due to "error" call
   * Then the error is not related to memcpys or memsets*/
  cu_error = GPUGetLastError();
  if (cu_error != GPUSuccess) {
    /* If we're here, assume something's messed up with our code, not with
     * CUDA. */
    error(
        "kernel launch: GPU error '%s' for task_subtype %s: cpuid=%i "
        "n_blocks=%i",
        GPUGetErrorString(cu_error), subtaskID_names[task_subtype], r->cpuid,
        n_blocks);
  }

}

__attribute__((always_inline)) INLINE static void finalise_gpu_metadata(
    struct gpu_offload_data *restrict buf) {

  const struct gpu_pack_metadata *md = &buf->md;
  struct gpu_md *gpu_md = &buf->gpu_md;
  
    if (md->n_leaves_packed >
    md->params.cell_start_end_buffer_size) {

  error(
      "GPU hydro cell_i_j_start_end overflow: "
      "n_leaves_packed=%d capacity=%d",
      md->n_leaves_packed,
      md->params.cell_start_end_buffer_size);
}
  
  /*Use tic for packing and tic2 for launch timing*/
  TIMER_TIC;
  for(int i = 0; i < md->n_leaves_packed; i++){
	  int index_i = md->my_index[i].x;
	  int index_j = md->my_index[i].y;
	  gpu_md->cell_i_j_start_end[i].x = md->unique_start_end[index_i].x;
	  gpu_md->cell_i_j_start_end[i].y = md->unique_start_end[index_i].y;
	  gpu_md->cell_i_j_start_end[i].z = md->unique_start_end[index_j].x;
	  gpu_md->cell_i_j_start_end[i].w = md->unique_start_end[index_j].y;
  }
  TIMER_TOC(timer_gpu_pack_f);
}

/**
 * @brief Wrapper to launch density tasks on the GPU.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch_density(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    GPUStream *stream, const float d_a, const float d_H) {

  /*Expand the start/end list from only the unique_start_end array into
   * the full metadata required by GPU threads.
   * This counts as packing but can only be done once we're ready to launch*/
  finalise_gpu_metadata(buf);

  TIMER_TIC;

  runner_gpu_launch(r, buf, stream, d_a, d_H, task_subtype_density);

  TIMER_TOC(timer_gpu_launch_d);
}

/**
 * @brief Wrapper to launch gradient tasks on the GPU.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch_gradient(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    GPUStream *stream, const float d_a, const float d_H) {

  /*Expand the start/end list from only the unique_start_end array into
    * the full metadata required by GPU threads.
	* This counts as packing but can only be done once we're ready to launch*/
  finalise_gpu_metadata(buf);

  TIMER_TIC;

  runner_gpu_launch(r, buf, stream, d_a, d_H, task_subtype_gradient);

  TIMER_TOC(timer_gpu_launch_g);
}

/**
 * @brief Wrapper to launch force tasks on the GPU.
 *
 * @param r the #runner
 * @param buf struct holding buffer arrays
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_launch_force(
    const struct runner *r, struct gpu_offload_data *restrict buf,
    GPUStream *stream, const float d_a, const float d_H) {

  /*Expand the start/end list from only the unique_start_end array into
    * the full metadata required by GPU threads.
	* This counts as packing but can only be done once we're ready to launch*/
  finalise_gpu_metadata(buf);

  TIMER_TIC;

  runner_gpu_launch(r, buf, stream, d_a, d_H, task_subtype_force);

  TIMER_TOC(timer_gpu_launch_f);
}

/**
 * @brief Generic function to pack tasks's data and launch them on the device
 * depending on the task subtype.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of GPU streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
__attribute__((always_inline)) INLINE static void runner_gpu_pack_and_launch(
    const struct runner *r, struct scheduler *s,
    struct gpu_offload_data *restrict buf, struct task *t, GPUStream *stream,
    const float d_a, const float d_H) {

  /* Grab handles */
  struct gpu_pack_metadata *md = &buf->md;
  int *task_first_packed_leaf = md->task_first_packed_leaf;
  int *task_last_packed_leaf = md->task_last_packed_leaf;
  /* Should we early exit? */
  if ((md->task_n_leaves == 0) &&
      (!md->launch_leftovers ||
       (md->launch_leftovers && md->n_leaves_packed == 0))) {
    /* Exception-handle the case where we found an active task with no cells
     * that need interacting. This can happen for a pair task when either one
     * or both cells involved are active, but their respective leaf cells are
     * too far apart to actually interact with each other.
     * If we're not launching leftovers, we can just skip doing any work on
     * this task. So just mark it as completed. However, if we're unlucky and
     * have to launch leftovers currently stored in the buffer, they may never
     * get launched otherwise. So only early-exit if we're not launching
     * leftovers too.
     * The third option to skip launching is if we're launching a single
     * leftover task that has no interacting cells and we have no previously
     * packed tasks. Not exception-handling this scenario leads to errors down
     * the line (e.g. bundle_size = 0). */

#ifdef SWIFT_DEBUG_CHECKS
    /* This could be benign if I failed to account for some weird scenario, but
     * an active self task should have at least one active self cell to do work
     * on. */
    if (t->type == task_type_self)
      error("Found active self task with zero interactions.");
#endif

    /* Unlock this task's resources. */
    task_unlock(t);
    t->gpu_unlocked = 1;

    runner_gpu_complete_hydro_task(r, s, t);

    /* We're done here. */
    return;
  }

  /* Nr of super-level tasks we've accounted for in the meda-data arrays. */
  int tind = md->tasks_in_list;

#ifdef SWIFT_DEBUG_CHECKS
  /* Check whether we'll be writing out of bounds. Allow for the special case
   * where we find a task with zero leaf cell pair interactions */
  if (tind > md->params.pack_size ||
      ((tind == md->params.pack_size && md->task_n_leaves != 0)))
    error(
        "Runner %d: Writing out of task_list array bounds: "
        "%d/%d, n_leaves_packed=%d, task_n_leaves=%d",
        r->id, tind, md->params.pack_size, md->n_leaves_packed,
        md->task_n_leaves);
#endif

  /*TODO: Note: This was md->n_leaves not md->n_leaves_packed, come back to this after
   * editing the function to follow unique sorting algo*/
  /* Keep track of index of first leaf cell pairs in lists per super-level pair
   * task in case we are packing more than one super-level task into this
   * buffer. */
  task_first_packed_leaf[tind] = md->n_leaves_packed;
  /* Same for the first particle index in particle buffers */
  md->task_first_packed_part[tind] = md->count_parts;

  /* Get pointer to task. Needed to enqueue dependencies after we're done. */
  md->task_list[tind] = t;

  /* Increment how many tasks we've accounted for */
  md->tasks_in_list++;

#ifdef SWIFT_DEBUG_CHECKS
  /* At this point, md->n_leaves_packed and md->n_leaves should be identical.
   * They will diverge during the main offloading loop below, but if they
   * aren't equal here, then something's wrong with our bookkeeping. */
  if (md->n_leaves_packed != md->n_leaves)
    error("Found leaf_pairs_packed=%d and n_leaves=%d", md->n_leaves_packed,
          md->n_leaves);
#endif

  /* Update the total number of leaf interactions we found through the
   * recursion. */
  md->n_leaves += md->task_n_leaves;

  /* How many leaf cell interactions do we want to offload at once? */
  const int target_n_leaves = md->params.pack_size;

  /* Counter for how many leaf cells of this task we've packed */
  int npacked = 0;

  /* Is this task's cell data currently unlocked? It comes in locked, but we
   * may unlock it during the offloading. */
  char unlocked = 0;

  /* Do we have a task with no active cells, but are launching leftovers? */
  char launch_empty_task_leftovers =
      (md->task_n_leaves == 0) && md->launch_leftovers;

  /* Now we go on to pack the particle data into the buffers. If we find enough
   * data (leaf cell pairs) for an offload, we launch. If there are leaf cell
   * pairs to pack after the launch, we pack those too after the launch and
   * unpacking is complete. By the end, all data will have been packed and some
   * of it (possibly all of it) will have been solved on the GPU already. */

  while ((npacked < md->task_n_leaves) || launch_empty_task_leftovers){

    /* We only need this for the first entry into the main loop. */
    launch_empty_task_leftovers = 0;

    /* Inside this loop, we're always working on the last task in our list. But
     * if we launch within this loop, we will shift data back to index 0
     * afterwards, so read the correct up-to-date task index here each time. */
    tind = md->tasks_in_list - 1;

    /* Lock this task's cell data. */
    if (unlocked) {
      /* Spin until you get the lock. */
      while (task_lock(t) != 1) {
      };
      unlocked = 0;
    }

#ifdef SWIFT_DEBUG_CHECKS
    if (md->n_leaves_packed >= md->params.leaf_buffer_size)
      error("Writing out of ci_leaves array bounds: %d/%d", md->n_leaves_packed,
            md->params.leaf_buffer_size);
#endif

    /* Grab handles. */
    struct cell *cii = md->ci_leaves[md->n_leaves_packed];
    struct cell *cjj = md->cj_leaves[md->n_leaves_packed];

    char launch_before_over_filling = 0;
    if (md->task_n_leaves > 0) {
#ifdef SWIFT_DEBUG_CHECKS
      if (cii->hydro.count == 0)
        error(
            "Found cell cii with particle count=0 during packing. "
            "It should have been excluded during the recursion.");
      if (cjj->hydro.count == 0)
        error(
            "Found cell cjj with particle count=0 during packing. "
            "It should have been excluded during the recursion.");
#endif
      TIMER_TIC;

      /* Check to see if we will go over packing limits in the next step
       * Necessary if cell heirarchy gets very deep and we have very large cells*/
      uint count_next = 0;
      /* Note we will have checked the task_n_leaves'th leaf computation to see
       * if it will overfill buffers before we start to pack so no issues here.
       * Also, we only want to check if we are at the penultimate leaf computation
       * before offloading pack_size computations*/
      if(npacked < md->task_n_leaves - 1 && npacked < md->params.pack_size - 1){
        struct cell *ci_next = md->ci_leaves[npacked + 1];
        struct cell *cj_next = md->cj_leaves[npacked + 1];
        count_next = max(ci_next->hydro.count, cj_next->hydro.count);
      }
      /*TODO: Replicate this with a member of struct md rather than calculate repeatedly*/
      int n_blocks_max = (md->params.part_buffer_size + GPU_THREAD_BLOCK_SIZE - 1)/GPU_THREAD_BLOCK_SIZE;
      /* Get how many blocks we have now */
      int n_blocks_current = md->n_blocks_packed + (max(cii->hydro.count, cjj->hydro.count)+ GPU_THREAD_BLOCK_SIZE - 1)/GPU_THREAD_BLOCK_SIZE;
      /* Get how many blocks we will end up with in the next packing cycle*/
      int n_blocks_next = n_blocks_current + (count_next + GPU_THREAD_BLOCK_SIZE - 1)/GPU_THREAD_BLOCK_SIZE;
      /* If we need to, raise the flag*/
      launch_before_over_filling = (n_blocks_next >= n_blocks_max) ? 1 : 0;
      /* Test to see if cells i and j have already been packed
       * cells i and j are the same cell for self tasks but use the same
       * function as for the pairs.
       * If cells are already packed, keep track of where
       * they're packed (index). If not, pack and store their index as unique*/
      /* Note that this increments md->count_parts, md->count_parts_unique and md->n_leaves_packed */
      pack_cell_particles_in_unique_list(r, s, buf, /*timer=*/1, t, cii, cjj, t->subtype);

      /*Record packing time*/
      if(t->subtype == task_subtype_density){
    	TIMER_TOC(timer_gpu_pack_d);
      }
      else if(t->subtype == task_subtype_gradient){
    	TIMER_TOC(timer_gpu_pack_g);
      }
      else if(t->subtype == task_subtype_force){
    	TIMER_TOC(timer_gpu_pack_f);
      }
#ifdef SWIFT_DEBUG_CHECKS
      else {
        error("Unknown task subtype %s", subtaskID_names[t->subtype]);
      }
#endif

      /* record how many leaves we've packed in total during this while loop */
      npacked++;
    }

    /* Update the current last leaf cell pair index of this task. */
    /* md->leaf_pairs_packed was incremented in runner_dopair_gpu_pack_<*>. */
    task_last_packed_leaf[tind] = md->n_leaves_packed;

    /* Can we launch? */
    if (md->n_leaves_packed == target_n_leaves) md->launch = 1;

    /* Are we launching, or are we launching leftovers AND have packed all
     * remaining leaves or are we launching before exceeding buffer array size? */
    if (md->launch ||
        (md->launch_leftovers && (npacked == md->task_n_leaves)) || launch_before_over_filling) {

      /* Let others touch data while we're doing GPU computations.
       * We need this task's data released for the unpacking procedure: If
       * there is another task in the list we're offloading which requires data
       * of a cell that this current task is locking, then we'll deadlock. */
      task_unlock(t);
      /* Take note that we unlocked this task. */
      t->gpu_unlocked = 1;
      unlocked = 1;

      if (t->subtype == task_subtype_density) {

        /* Launch the GPU offload */
        runner_gpu_launch_density(r, buf, stream, d_a, d_H);

        /* Unpack the results into CPU memory */
        runner_gpu_unpack_density(r, s, buf, npacked);

      } else if (t->subtype == task_subtype_gradient) {

        /* Launch the GPU offload */
        runner_gpu_launch_gradient(r, buf, stream, d_a, d_H);

        /* Unpack the results into CPU memory */
        runner_gpu_unpack_gradient(r, s, buf, npacked);

      } else if (t->subtype == task_subtype_force) {

        /* Launch the GPU offload */
        runner_gpu_launch_force(r, buf, stream, d_a, d_H);

        /* Unpack the results into CPU memory */
        runner_dopair_gpu_unpack_force(r, s, buf, npacked);

      }
#ifdef SWIFT_DEBUG_CHECKS
      else {
        error("Unknown task subtype %s", subtaskID_names[t->subtype]);
      }
#endif

      if (npacked == md->task_n_leaves) {

        /* We have launched, finished all leaf cell pairs, and are done. */
        /* Reset all buffers and counters. */
        gpu_pack_metadata_reset(md, /*reset_leaves_lists=*/1);
        gpu_data_buffers_reset(buf);

      } else {

        /* We'll continue with this packing and offloading loop. Clear out the
         * buffers and the metadata, then fill in whatever's necessary for us
         * to continue. After this operation, there will be no packed data in
         * the buffers. The only thing we need is the list of leaf cells that
         * are yet to be packed and offloaded, and associated counters.*/

        /* Store this before it's gone. */
        /* How many leaves do we still need to go through? */
        int n_leaves_new = md->n_leaves - md->n_leaves_packed;
        /* How many leaves does this task have in total? */
        int task_n_leaves = md->task_n_leaves;
        /* Store launch_leftovers in case we still need to do that after we
         * finish packing all leaf cell pairs */
        char launch_leftovers = md->launch_leftovers;

        /* Shift the leaf cells down to index 0 in their arrays. */
        /* Reminder: md->n_leaves_packed is the current number of leaf pairs
         * in the buffers. md->n_leaves is the total number of leaf pairs we
         * have identified for offloading, including all of this task's leaves.
         */
        for (int i = md->n_leaves_packed; i < md->n_leaves; i++) {
          const int shift_ind = i - md->n_leaves_packed;
          md->ci_leaves[shift_ind] = md->ci_leaves[i];
          md->cj_leaves[shift_ind] = md->cj_leaves[i];
#ifdef SWIFT_DEBUG_CHECKS
          md->ci_leaves[i] = NULL;
          md->cj_leaves[i] = NULL;
#endif
        }

        /* Reset all the buffers and metadata. We still need the rest of the
         * leaf cells we found during the recursion but haven't packed yet, so
         * don't reset those. */
        gpu_pack_metadata_reset(md, /*reset_leaves_lists=*/0);
        gpu_data_buffers_reset(buf);

        /* Now fill in relevant data. At this point, nothing is packed. */
        md->launch = 0;
        md->launch_leftovers = launch_leftovers;
        md->task_list[0] = t;
        md->n_leaves = n_leaves_new;
        md->task_n_leaves = task_n_leaves;
        md->tasks_in_list = 1;

        /* Whatever the remaining leaf cells are, they will belong to the
         * current task. Any previous task will already have been offloaded. */
        task_first_packed_leaf[0] = 0; /* First index is now 0 */
        task_last_packed_leaf[0] = 0;  /* Nothing's packed yet. */
        /* Same for first particle index of task */
        md->task_first_packed_part[0] = 0;

      } /* Launched, but not finished packing */
    } /* if launch or launch_leftovers */
    if(launch_before_over_filling)
      message("Launched before overfilling");
  } /* while npacked < md->task_n_leaves */

  /* We're done with this task's data: Everything we'll need has been copied
   * into buffers. So we can release the cell locks now. */
  if (!unlocked) {
  task_unlock(t);
  t->gpu_unlocked = 1;
}

  /* Reset flags too. */
  md->launch_leftovers = 0;
  md->launch = 0;
}

/**
 * @brief Flush any partially packed hydro GPU work.
 *
 * @return 1 if a GPU batch was flushed, 0 if the buffer was empty.
 */
static int runner_gpu_flush_hydro_buffer(
    const struct runner *r,
    struct scheduler *s,
    struct gpu_offload_data *restrict buf,
    GPUStream *stream,
    const enum task_subtypes subtype,
    const float d_a,
    const float d_H) {

  struct gpu_pack_metadata *md = &buf->md;

  /* Nothing waiting in this hydro buffer. */
  if (md->n_leaves_packed == 0) {

    if (md->tasks_in_list != 0)
      error(
          "Hydro GPU buffer has %d stored tasks but no packed leaves "
          "for subtype %s.",
          md->tasks_in_list, subtaskID_names[subtype]);

    return 0;
  }

  if (md->tasks_in_list <= 0)
    error(
        "Hydro GPU buffer contains %d packed leaves but no stored tasks "
        "for subtype %s.",
        md->n_leaves_packed, subtaskID_names[subtype]);

  /*
   * The final task in the buffer has now had all of its leaf interactions
   * packed. runner_gpu_unpack_pre_sorted() uses this value to decide whether
   * that final scheduler task is complete.
   */
  const int npacked = md->task_n_leaves;

  switch (subtype) {

    case task_subtype_density:

      runner_gpu_launch_density(
          r, buf, stream, d_a, d_H);

      runner_gpu_unpack_density(
          r, s, buf, npacked);

      break;

#ifdef EXTRA_HYDRO_LOOP
    case task_subtype_gradient:

      runner_gpu_launch_gradient(
          r, buf, stream, d_a, d_H);

      runner_gpu_unpack_gradient(
          r, s, buf, npacked);

      break;
#endif

    case task_subtype_force:

      runner_gpu_launch_force(
          r, buf, stream, d_a, d_H);

      runner_dopair_gpu_unpack_force(
          r, s, buf, npacked);

      break;

    default:

      error("Invalid hydro GPU flush subtype %s.",
            subtaskID_names[subtype]);
  }

  /*
   * All work that was stored in this partial buffer has now been
   * launched, unpacked and completed.
   */
  gpu_pack_metadata_reset(md, /*reset_leaves_lists=*/1);
  gpu_data_buffers_reset(buf);

  return 1;
}

/**
 * @brief Run the hydro density self tasks on GPU
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of GPU streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
static void runner_doself_gpu_density(const struct runner *r,
                                      struct scheduler *s,
                                      struct gpu_offload_data *buf,
                                      struct task *t, GPUStream *stream,
                                      const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_doself_gpu_recurse(r, s, buf, t->ci, /*depth=*/0, /*timer=*/1,
                            t->subtype);

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Run the hydro gradient self tasks on GPU
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of GPU streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
static void runner_doself_gpu_gradient(const struct runner *r,
                                       struct scheduler *s,
                                       struct gpu_offload_data *buf,
                                       struct task *t, GPUStream *stream,
                                       const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Pack the data. */
  runner_doself_gpu_recurse(r, s, buf, t->ci, /*depth=*/0, /*timer=*/1,
                            t->subtype);

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Run the hydro force self tasks on GPU
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param buf the buffer to use for offloading
 * @param t the #task
 * @param stream array of GPU streams to use for offloading
 * @param d_a current expansion scale factor
 * @param d_H current Hubble constant
 */
static void runner_doself_gpu_force(const struct runner *r, struct scheduler *s,
                                    struct gpu_offload_data *buf,
                                    struct task *t, GPUStream *stream,
                                    const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_doself_gpu_recurse(r, s, buf, t->ci, /*depth=*/0, /*timer=*/1,
                            t->subtype);

  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);

}

/**
 * @brief Top level runner function to solve hydro density pair tasks on GPU.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param ci first #cell to interact
 * @param cj second #cell to interact
 * @param buf struct holding buffer arrays
 * @param t the current task
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
static void runner_dopair_gpu_density(const struct runner *r,
                                      struct scheduler *s, struct cell *ci,
                                      struct cell *cj,
                                      struct gpu_offload_data *restrict buf,
                                      struct task *t, GPUStream *stream,
                                      const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_dopair_gpu_recurse(r, s, buf, ci, cj, /*depth=*/0, /*timer=*/1,
                            t->subtype);

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Top level runner function to solve hydro gradient pair tasks on GPU.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param ci first #cell to interact
 * @param cj second #cell to interact
 * @param buf struct holding buffer arrays
 * @param t the current task
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
static void runner_dopair_gpu_gradient(const struct runner *r,
                                       struct scheduler *s, struct cell *ci,
                                       struct cell *cj,
                                       struct gpu_offload_data *restrict buf,
                                       struct task *t, GPUStream *stream,
                                       const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively */
  runner_dopair_gpu_recurse(r, s, buf, ci, cj, /*depth=*/0, /*timer=*/1,
                            t->subtype);

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

/**
 * @brief Top level runner function to solve hydro force pair tasks on GPU.
 *
 * @param r the #runner
 * @param s the #scheduler
 * @param ci first #cell to interact
 * @param cj second #cell to interact
 * @param buf struct holding buffer arrays
 * @param t the current task
 * @param stream array of streams to use during offloading
 * @param d_a the current expansion scale factor
 * @param d_H the current Hubble constant
 */
static void runner_dopair_gpu_force(const struct runner *r, struct scheduler *s,
                                    struct cell *ci, struct cell *cj,
                                    struct gpu_offload_data *restrict buf,
                                    struct task *t, GPUStream *stream,
                                    const float d_a, const float d_H) {

  /* Reset leaf cell counter for this task before we recurse down */
  buf->md.task_n_leaves = 0;

  /* Collect cell interaction data recursively*/
  runner_dopair_gpu_recurse(r, s, buf, ci, cj, /*depth=*/0, /*timer=*/1,
                            t->subtype);

  /* pack the data and run, if enough data has been gathered */
  runner_gpu_pack_and_launch(r, s, buf, t, stream, d_a, d_H);
}

#ifdef __cplusplus
}
#endif

#endif /* RUNNER_GPU_PACK_FUNCTIONS_H */
