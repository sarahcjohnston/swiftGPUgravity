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
#ifndef GPU_PART_PACK_FUNCTIONS_H
#define GPU_PART_PACK_FUNCTIONS_H

/**
 * @file cuda/gpu_part_pack_functions.h
 * @brief Functions related to packing and unpacking particles to/from a cell.
 * This needs to be specific to any hydro scheme/SPH flavour.
 */

#include "active.h"
#include "cell.h"
#include "gpu_offload_data.h"
#include "gpu_part_accessors.h"
#include "timeline.h"

/**
 * @brief Smoothing length to pack for a particle.
 *
 * Inhibited particles (gas converted to a star, swallowed by a black hole or
 * otherwise removed) stay in the cell arrays until the next rebuild. The CPU
 * interaction loops skip them both as particle i and as neighbour j. On the
 * GPU we flag them with h = 0: every neighbour function skips particles with
 * h <= 0 before using them in any way.
 *
 * @param p the #part
 */
__attribute__((always_inline)) INLINE static float gpu_part_pack_h(
    const struct part *restrict p) {
  return (part_get_time_bin(p) == time_bin_inhibited) ? 0.f : part_get_h(p);
}

/**
 * @brief Unpacks the density data from GPU buffers into cell's particle arrays
 *
 * @param c the #cell
 * @param parts_buffer the "receive" buffer to copy from
 * @param unpack_ind the index in parts_buffer to start copying from
 * @param count number of particles to unpack
 * @param e the #engine
 */
__attribute__((always_inline)) INLINE static void gpu_unpack_part_density(
    struct cell *restrict c,
    const struct gpu_part_recv_d *restrict parts_buffer, const int unpack_ind,
    const int count, const struct engine *e) {

  const struct gpu_part_recv_d *parts_recv = &parts_buffer[unpack_ind];

  const int limit_min_h = 0;
  const int limit_max_h = 1;

  /* Get the depth limits (if any) */
  const char min_depth = limit_max_h ? c->depth : 0;
  const char max_depth = limit_min_h ? c->depth : CHAR_MAX;

#ifdef SWIFT_DEBUG_CHECKS
  /* Get the limits in h (if any) */
  const float h_min = limit_min_h ? c->h_min_allowed : 0.;
  const float h_max = limit_max_h ? c->h_max_allowed : FLT_MAX;
#endif

  for (int i = 0; i < count; i++) {

    struct part *p = &c->hydro.parts[i];

    /* Inhibited particles were packed with h = 0 and excluded on the GPU;
     * nothing is unpacked into them. */
    if (part_is_inhibited(p, e)) continue;

    /*Check to see if we should unpack particle i*/
    const char depth_i = part_get_depth_h(p);
    const int pi_active = part_is_active(p, e);
    const int doi = pi_active && (depth_i >= min_depth) &&
                    (depth_i <= max_depth);

    if (!doi) continue;

#ifdef SWIFT_DEBUG_CHECKS
    const float h = part_get_h(p);
    if (h < h_min || h >= h_max) error("Inappropriate h for this level!");
#endif

    struct gpu_part_recv_d pr = parts_recv[i];

    float rho = part_get_rho(p) + pr.rho_rhodh_wcount_wcount_dh.x;
    part_set_rho(p, rho);

    float rho_dh = part_get_rho_dh(p) + pr.rho_rhodh_wcount_wcount_dh.y;
    part_set_rho_dh(p, rho_dh);

    float wcount = part_get_wcount(p) + pr.rho_rhodh_wcount_wcount_dh.z;
    part_set_wcount(p, wcount);

    float wcount_dh = part_get_wcount_dh(p) + pr.rho_rhodh_wcount_wcount_dh.w;
    part_set_wcount_dh(p, wcount_dh);

    float *rot_v = part_get_rot_v(p);
    rot_v[0] += pr.rot_vx_div_v.x;
    rot_v[1] += pr.rot_vx_div_v.y;
    rot_v[2] += pr.rot_vx_div_v.z;

    float div_v = part_get_div_v(p) + pr.rot_vx_div_v.w;
    part_set_div_v(p, div_v);

#if defined(CHEMISTRY_EAGLE)
    /* Add the neighbour sums of the smoothed abundances, exactly where
     * runner_iact_nonsym_chemistry() accumulates them on the CPU. The
     * accumulators were zeroed by chemistry_init_part(); the self term and
     * the normalisation are applied later by chemistry_end_density(). */
    struct chemistry_part_data *chd = part_get_chemistry_data(p);
    for (int k = 0; k < GPU_HYDRO_CHEM_ELEMENTS; k++)
      chd->smoothed_metal_mass_fraction[k] += pr.smoothed_chem[k];
    chd->smoothed_metal_mass_fraction_total +=
        pr.smoothed_chem[GPU_HYDRO_CHEM_TOTAL_METALS];
    chd->smoothed_iron_mass_fraction_from_SNIa +=
        pr.smoothed_chem[GPU_HYDRO_CHEM_IRON_SNIA];
#endif
  }
}

/**
 * @brief Unpacks the gradient data from GPU buffers into cell's particle arrays
 *
 * @param c the #cell
 * @param parts_buffer the "receive" buffer to copy from
 * @param unpack_ind the index in parts_buffer to start copying from
 * @param count number of particles to unpack
 * @param e the #engine
 */
__attribute__((always_inline)) INLINE static void gpu_unpack_part_gradient(
    struct cell *restrict c,
    const struct gpu_part_recv_g *restrict parts_buffer, const int unpack_ind,
    const int count, const struct engine *e) {

  const struct gpu_part_recv_g *parts_recv = &parts_buffer[unpack_ind];

  const int limit_min_h = 0;
  const int limit_max_h = 1;

  /* Get the depth limits (if any) */
  const char min_depth = limit_max_h ? c->depth : 0;
  const char max_depth = limit_min_h ? c->depth : CHAR_MAX;

#ifdef SWIFT_DEBUG_CHECKS
  /* Get the limits in h (if any) */
  const float h_min = limit_min_h ? c->h_min_allowed : 0.;
  const float h_max = limit_max_h ? c->h_max_allowed : FLT_MAX;
#endif

  for (int i = 0; i < count; i++) {

    struct part *p = &c->hydro.parts[i];

    /* Inhibited particles were packed with h = 0 and excluded on the GPU;
     * nothing is unpacked into them. */
    if (part_is_inhibited(p, e)) continue;

    /*Check to see if we should unpack particle i*/
    const char depth_i = part_get_depth_h(p);
    const int pi_active = part_is_active(p, e);
    const int doi = pi_active && (depth_i >= min_depth) &&
                    (depth_i <= max_depth);

    if (!doi) continue;

#ifdef SWIFT_DEBUG_CHECKS
    const float h = part_get_h(p);
    if (h < h_min || h >= h_max) error("Inappropriate h for this level!");
#endif

    struct gpu_part_recv_g pr = parts_recv[i];

    float avisc_old = part_get_alpha_visc_max_ngb(p);
    float avisc = fmaxf(avisc_old, pr.aviscmax_vsig_lapu.x);
    part_set_alpha_visc_max_ngb(p, avisc);

    float vsig = fmaxf(pr.aviscmax_vsig_lapu.y, part_get_v_sig(p));
    part_set_v_sig(p, vsig);

    float lu = pr.aviscmax_vsig_lapu.z + part_get_laplace_u(p);
    part_set_laplace_u(p, lu);
  }
}

/**
 * @brief Unpacks the force data from GPU buffers into cell's particle arrays
 *
 * @param c the #cell
 * @param parts_buffer the "receive" buffer to copy from
 * @param unpack_ind the index in parts_buffer to start copying from
 * @param count number of particles to unpack
 * @param e the #engine
 */
__attribute__((always_inline)) INLINE static void gpu_unpack_part_force(
    struct cell *restrict c,
    const struct gpu_part_recv_f *restrict parts_buffer, const int unpack_ind,
    const int count, const struct engine *e) {

  const struct gpu_part_recv_f *parts_recv = &parts_buffer[unpack_ind];

  const int limit_min_h = 0;
  const int limit_max_h = 1;

  /* Get the depth limits (if any) */
  const char min_depth = limit_max_h ? c->depth : 0;
  const char max_depth = limit_min_h ? c->depth : CHAR_MAX;

#ifdef SWIFT_DEBUG_CHECKS
  /* Get the limits in h (if any) */
  const float h_min = limit_min_h ? c->h_min_allowed : 0.;
  const float h_max = limit_max_h ? c->h_max_allowed : FLT_MAX;
#endif

  for (int i = 0; i < count; i++) {

    struct part *restrict p = &c->hydro.parts[i];

    /* Inhibited particles were packed with h = 0 and excluded on the GPU;
     * nothing is unpacked into them. */
    if (part_is_inhibited(p, e)) continue;

    /*Check to see if we should unpack particle i*/
    const char depth_i = part_get_depth_h(p);
    const int pi_active = part_is_active(p, e);
    const int doi = pi_active && (depth_i >= min_depth) &&
                    (depth_i <= max_depth);

    if (!doi) continue;

#ifdef SWIFT_DEBUG_CHECKS
    const float h = part_get_h(p);
    if (h < h_min || h >= h_max) error("Inappropriate h for this level!");
#endif

    struct gpu_part_recv_f pr = parts_recv[i];
    
    static int force_debug_count = 0;

    float *a = part_get_a_hydro(p);
    a[0] += pr.a_hydro.x;
    a[1] += pr.a_hydro.y;
    a[2] += pr.a_hydro.z;

    float u_dt = pr.udt_hdt.x + part_get_u_dt(p);
    part_set_u_dt(p, u_dt);

    float h_dt = pr.udt_hdt.y + part_get_h_dt(p);
    part_set_h_dt(p, h_dt);

    timebin_t mintbin = min(part_get_timestep_limiter_min_ngb_time_bin(p), pr.minngbtb);
    if(mintbin > 0)
    	part_set_timestep_limiter_min_ngb_time_bin(p, mintbin);
  }
}

/**
 * @brief Packs the cell particle data for density interactions into the
 * CPU-side buffers.
 *
 * @param c the #cell
 * @param parts_buffer the buffer to pack into
 * @param pack_ind the first free index in the buffer arrays to copy data into
 * @param shift periodic boundary shift
 * @param cjstart start index of cell cj's particles (which cell ci is to be
 * interacted with) in buffer
 * @param cjend end index of cell cj's particles (which cell ci is to be
 * interacted with) in buffer
 */
__attribute__((always_inline)) INLINE static void gpu_pack_part_density(
    const struct cell *restrict c,
    struct gpu_part_send_d *restrict parts_buffer, const int pack_ind) {

  /* Grab handles */
  const int count = c->hydro.count;
  const struct part *parts = c->hydro.parts;

  for (int i = 0; i < count; i++) {

    const struct part *p = &parts[i];
    
    struct gpu_part_data_d *ps = &parts_buffer[pack_ind + i].p_data;

    const double *x = part_get_const_x(p);
    ps->x_y.x = x[0];
    ps->x_y.y = x[1];
    ps->z_h.x = x[2];
    ps->z_h.y = gpu_part_pack_h(p);

    const float *v = part_get_const_v(p);
    ps->vx_m.x = v[0];
    ps->vx_m.y = v[1];
    ps->vx_m.z = v[2];
    ps->vx_m.w = part_get_mass(p);

#if defined(CHEMISTRY_EAGLE)
    /* Un-smoothed abundances, in the order of runner_iact_nonsym_chemistry() */
    const struct chemistry_part_data *chd = part_get_const_chemistry_data(p);
    for (int k = 0; k < GPU_HYDRO_CHEM_ELEMENTS; k++)
      ps->chem[k] = chd->metal_mass_fraction[k];
    ps->chem[GPU_HYDRO_CHEM_TOTAL_METALS] = chd->metal_mass_fraction_total;
    ps->chem[GPU_HYDRO_CHEM_IRON_SNIA] = chd->iron_mass_fraction_from_SNIa;
    ps->chem[GPU_HYDRO_CHEM_PADDED - 1] = 0.f;
#endif
  }
  /*We've packed all the particles. Now insert the cell position
   *  into the count index*/
  parts_buffer[pack_ind + count].c_loc.x.x = c->loc[0];
  parts_buffer[pack_ind + count].c_loc.x.y = c->loc[1];
  parts_buffer[pack_ind + count].c_loc.x.z = c->loc[2];
}

/**
 * @brief Packs the cell particle data for gradient interactions into
 * the CPU-side buffers.
 *
 * @param ci the #cell
 * @param parts_buffer the buffer to pack into
 * @param pack_ind the first free index in the buffer arrays to copy data into
 * @param shift periodic boundary shift
 * @param cjstart start index of cell cj's particles (which cell ci is to be
 * interacted with) in buffer
 * @param cjend end index of cell cj's particles (which cell ci is to be
 * interacted with) in buffer
 */
__attribute__((always_inline)) INLINE static void gpu_pack_part_gradient(
    const struct cell *restrict c,
    struct gpu_part_send_g *restrict parts_buffer, const int pack_ind) {

  /* Grab handles */
  const int count = c->hydro.count;
  const struct part *parts = c->hydro.parts;

  for (int i = 0; i < count; i++) {

    const struct part *p = &parts[i];
    
    struct gpu_part_data_g *ps = &parts_buffer[pack_ind + i].p_data;

    const double *x = part_get_const_x(p);
    ps->x_y.x = x[0];
    ps->x_y.y = x[1];
    ps->z_h.x = x[2];
    ps->z_h.y = gpu_part_pack_h(p);

    const float *v = part_get_const_v(p);
    ps->vx_m.x = v[0];
    ps->vx_m.y = v[1];
    ps->vx_m.z = v[2];
    ps->vx_m.w = part_get_mass(p);

    ps->u_rho_c_aviscmax.x = part_get_u(p);
    ps->u_rho_c_aviscmax.y = part_get_rho(p);
    ps->u_rho_c_aviscmax.z = part_get_soundspeed(p);
    ps->u_rho_c_aviscmax.w = part_get_alpha_visc_max_ngb(p);

    ps->avisc_vsig.x = part_get_alpha_av(p);
    ps->avisc_vsig.y = part_get_v_sig(p);

  }
  /*We've packed all the particles. Now insert the cell position into the count index*/
  parts_buffer[pack_ind + count].c_loc.x.x = c->loc[0];
  parts_buffer[pack_ind + count].c_loc.x.y = c->loc[1];
  parts_buffer[pack_ind + count].c_loc.x.z = c->loc[2];
}

/**
 * @brief Packs the cell particle data for force interactions into the
 * CPU-side buffers.
 *
 * @param ci the #cell
 * @param parts_buffer the buffer to pack into
 * @param pack_ind the first free index in the buffer arrays to copy data into
 * @param shift periodic boundary shift
 * @param cjstart start index of cell cj's particles (which cell ci is to be
 * interacted with) in buffer
 * @param cjend end index of cell cj's particles (which cell ci is to be
 * interacted with) in buffer
 */
__attribute__((always_inline)) INLINE static void gpu_pack_part_force(
    const struct cell *restrict ci,
    struct gpu_part_send_f *restrict parts_buffer, const int pack_ind) {

  const int count = ci->hydro.count;
  const struct part *parts = ci->hydro.parts;

  for (int i = 0; i < count; i++) {

    const struct part *p = &parts[i];

    /* Access the correct element of the send buffer. */
    struct gpu_part_send_f *dst = &parts_buffer[pack_ind + i];

    const double *x = part_get_const_x(p);
    dst->p_data.x_y.x = x[0];
    dst->p_data.x_y.y = x[1];
    dst->p_data.z_h.x = x[2];
    dst->p_data.z_h.y = gpu_part_pack_h(p);

    const float *v = part_get_const_v(p);
    dst->p_data.vx_m.x = v[0];
    dst->p_data.vx_m.y = v[1];
    dst->p_data.vx_m.z = v[2];
    dst->p_data.vx_m.w = part_get_mass(p);

    dst->p_data.u_rho_f_p.x = part_get_u(p);
    dst->p_data.u_rho_f_p.y = part_get_rho(p);
    dst->p_data.u_rho_f_p.z = part_get_f_gradh(p);
    dst->p_data.u_rho_f_p.w = part_get_pressure(p);

    dst->p_data.bals_c_avisc_adiff.x = part_get_balsara(p);
    dst->p_data.bals_c_avisc_adiff.y = part_get_soundspeed(p);
    dst->p_data.bals_c_avisc_adiff.z = part_get_alpha_av(p);
    dst->p_data.bals_c_avisc_adiff.w = part_get_alpha_diff(p);

    dst->p_data.timebin_minngbtimebin.x = part_get_time_bin(p);
    dst->p_data.timebin_minngbtimebin.y =
        part_get_timestep_limiter_min_ngb_time_bin(p);

    /* Inhibited particles (h = 0) are skipped on the GPU; their limiter
     * data may be stale. */
    if (part_get_time_bin(p) != time_bin_inhibited &&
        part_get_timestep_limiter_min_ngb_time_bin(p) == 0)
      error("Zero min timebin");
  }

  /* We've packed all the particles. Now insert the cell position
     into the count index. */
  parts_buffer[pack_ind + count].c_loc.x.x = ci->loc[0];
  parts_buffer[pack_ind + count].c_loc.x.y = ci->loc[1];
  parts_buffer[pack_ind + count].c_loc.x.z = ci->loc[2];
}

#endif /* GPU_PART_PACK_FUNCTIONS_H */
