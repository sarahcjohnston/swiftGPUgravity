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
#ifndef SWIFT_GPU_HYDRO_GUARDS_H
#define SWIFT_GPU_HYDRO_GUARDS_H

/**
 * @file cuda/gpu_hydro_guards.h
 * @brief Compile-time whitelist of the configurations the GPU hydro path
 * implements.
 *
 * When a hydro task is off-loaded, the GPU kernels REPLACE the CPU
 * interaction loops, including every per-pair hook those loops call
 * (see runner_doiact_functions_hydro.h). The GPU path implements:
 *   - density:  SPHENIX density, EAGLE chemistry smoothing;
 *   - gradient: SPHENIX gradient;
 *   - force:    SPHENIX force, the time-step limiter's time-bin minimum.
 * Any configuration whose CPU loops would do more than this must fail to
 * compile rather than silently lose physics. This header contains
 * pre-processor checks only, so that both the host and the device compiler
 * can include it.
 */

/* Config parameters. */
#include <config.h>

/* Hydro scheme, dimension and kernel. */
#if !defined(SPHENIX_SPH)
#error "GPU hydro requires --with-hydro=sphenix."
#endif
#if !defined(HYDRO_DIMENSION_3D)
#error "GPU hydro requires --with-hydro-dimension=3."
#endif
#if !defined(CUBIC_SPLINE_KERNEL) && !defined(WENDLAND_C2_KERNEL)
#error "GPU hydro supports only --with-kernel=cubic-spline or wendland-C2."
#endif

/* MHD: IACT_MHD / IACT_NONSYM_MHD and the MHD signal velocity are not
 * implemented on the GPU. */
#if !defined(NONE_MHD)
#error "GPU hydro does not implement MHD (requires --with-mhd=none)."
#endif

/* Chemistry: the density-loop smoothing is implemented for EAGLE only; the
 * gradient- and force-loop diffusion hooks are not implemented at all
 * (they are empty for 'none' and 'EAGLE'). This excludes GEAR,
 * GEAR_DIFFUSION, AGORA, COLIBRE, QLA and any other chemistry model. */
#if !defined(CHEMISTRY_NONE) && !defined(CHEMISTRY_EAGLE)
#error "GPU hydro implements only --with-chemistry=none or EAGLE."
#endif

/* Pressure floor: runner_iact_(nonsym_)pressure_floor is not implemented
 * (non-empty for GEAR). */
#if !defined(PRESSURE_FLOOR_NONE)
#error "GPU hydro requires --with-pressure-floor=none."
#endif

/* Star formation: runner_iact_(nonsym_)star_formation is not implemented
 * (empty for 'none' and 'EAGLE'; non-empty for e.g. GEAR). */
#if !defined(STAR_FORMATION_NONE) && !defined(STAR_FORMATION_EAGLE)
#error "GPU hydro implements only --with-star-formation=none or EAGLE."
#endif

/* Sinks: runner_iact_(nonsym_)sink is not implemented. */
#if !defined(SINK_NONE)
#error "GPU hydro requires --with-sink=none."
#endif

/* Radiative transfer: runner_iact_(nonsym_)rt_timebin is not implemented. */
#if !defined(RT_NONE)
#error "GPU hydro requires --with-rt=none."
#endif

/* Adaptive softening: the density correction term and the force term are
 * not implemented. */
#if defined(ADAPTIVE_SOFTENING)
#error "GPU hydro does not implement adaptive gravitational softening."
#endif

/* Debugging counters accumulated in the CPU interaction functions. */
#if defined(SWIFT_HYDRO_DENSITY_CHECKS)
#error "GPU hydro does not implement SWIFT_HYDRO_DENSITY_CHECKS."
#endif

#endif /* SWIFT_GPU_HYDRO_GUARDS_H */
