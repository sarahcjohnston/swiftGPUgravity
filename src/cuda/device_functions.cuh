/*******************************************************************************
 * This file is part of SWIFT.
 * Copyright (c) 2025 Abouzied M. A. Nasar (abouzied.nasar@manchester.ac.uk)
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

#ifndef DEVICE_FUNCTIONS_H
#define DEVICE_FUNCTIONS_H
#include "../../config.h"

#include <math.h>

/* Compile-time whitelist of the configurations the GPU hydro path supports */
#include "gpu_hydro_guards.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Local headers. */
// #include "../dimension.h"
// #include "../error.h"
// #include "../inline.h"
// #include "../minmax.h"
// #include "../vector.h"

// Is this even necessary? Probably not as our code will operate differently
#define num_cuda_threads 128

/* The GPU hydro kernels are written for three dimensions only. */
#if !defined(HYDRO_DIMENSION_3D)
#error "GPU hydro device code requires HYDRO_DIMENSION_3D."
#endif

/* Kernel constants come from the host header kernel_hydro.h itself, so the
 * device always uses the configured kernel. The device code has been checked
 * against these two kernels only; anything else must not silently fall
 * back. */
#if !defined(CUBIC_SPLINE_KERNEL) && !defined(WENDLAND_C2_KERNEL)
#error \
    "GPU hydro device code supports only the cubic-spline and Wendland-C2 kernels."
#endif
#include "gpu_mapping.h"

/* kernel_hydro.h includes dimension.h, whose host SIMD functions (C casts
 * to the vector union) nvcc's C++ front end rejects when SWIFT is built with
 * hand vectorisation; config.h, which has no include guard, is included
 * again by every header, so the vectorisation cannot be switched off for
 * this include. The device code needs nothing from dimension.h but
 * hydro_dimension: skip it. */
#ifndef SWIFT_DIMENSION_H
#define SWIFT_DIMENSION_H
#endif
#ifndef hydro_dimension
#define hydro_dimension 3.f
#endif
#include "kernel_hydro.h"

/* The kernel tables of kernel_hydro.h are host arrays, which device code
 * cannot read. Device copies in constant memory are filled from them by
 * d_kernel_upload_tables(), which must run once per device before any hydro
 * kernel (runner_gpu_init() does it through gpu_upload_kernel_hydro_tables()).
 */
__constant__ float d_kernel_poly_origin[kernel_poly_ivals + 1];
__constant__ float
    d_kernel_poly_coeffs[(kernel_poly_degree + 1) * (kernel_poly_ivals + 1)];

/**
 * @brief Copies the host kernel tables to the current device.
 *
 * @return GPUSuccess or the first GPU runtime error.
 */
static GPUError d_kernel_upload_tables(void) {
#if defined(WITH_HIP)
  GPUError err =
      hipMemcpyToSymbol(HIP_SYMBOL(d_kernel_poly_origin), kernel_poly_origin,
                        sizeof(kernel_poly_origin));
  if (err != GPUSuccess) return err;
  return hipMemcpyToSymbol(HIP_SYMBOL(d_kernel_poly_coeffs), kernel_poly_coeffs,
                           sizeof(kernel_poly_coeffs));
#else
  GPUError err = cudaMemcpyToSymbol(d_kernel_poly_origin, kernel_poly_origin,
                                    sizeof(kernel_poly_origin));
  if (err != GPUSuccess) return err;
  return cudaMemcpyToSymbol(d_kernel_poly_coeffs, kernel_poly_coeffs,
                            sizeof(kernel_poly_coeffs));
#endif
}

/*! Cosmology default beta=3.0.
 * Alpha can be set in the parameter file.
 * Beta is defined as in e.g. Price (2010) Eqn (103) */
#define const_viscosity_beta 3.0f

/**
 * @brief Returns the argument to the power given by the dimension plus one
 *
 * Computes \f$x^{d+1}\f$.
 */
__device__ float d_pow_dimension_plus_one(float x) {

#if defined(HYDRO_DIMENSION_3D)

  const float x2 = x * x;
  return x2 * x2;

#elif defined(HYDRO_DIMENSION_2D)

  return x * x * x;

#elif defined(HYDRO_DIMENSION_1D)

  return x * x;

#else

#error "GPU hydro device code: the dimension is not defined or unsupported."

#endif
}

/**
 * @brief Return the argument to the power three adiabatic index minus five over
 * two.
 *
 * Computes \f$x^{(3\gamma - 5)/2}\f$.
 *
 * @param x Argument
 */
__device__ float d_pow_three_gamma_minus_five_over_two(float x) {
#if defined(HYDRO_GAMMA_5_3)

  return 1.f; /* x^(0) */

#elif defined(HYDRO_GAMMA_7_5)

  return powf(x, -0.4f); /* x^(-2/5) */

#elif defined(HYDRO_GAMMA_4_3)

  return 1.f / sqrtf(x); /* x^(-1/2) */

#elif defined(HYDRO_GAMMA_2_1)

  return sqrtf(x); /* x^(1/2) */

#else

#error \
    "GPU hydro device code: the adiabatic index is not defined or unsupported."

#endif
}

/**
 * @brief Computes the kernel function and its derivative.
 *
 * The kernel function needs to be mutliplied by \f$h^{-d}\f$ and the gradient
 * by \f$h^{-(d+1)}\f$, where \f$d\f$ is the dimensionality of the problem.
 *
 * Returns 0 if \f$u > \gamma = H/h\f$.
 *
 * @param u The ratio of the distance to the smoothing length \f$u = x/h\f$.
 * @param W (return) The value of the kernel function \f$W(x,h)\f$.
 * @param dW_dx (return) The norm of the gradient of \f$|\nabla W(x,h)|\f$.
 */
__device__ void d_kernel_deval(float u, float *__restrict__ W,
                               float *__restrict__ dW_dx) {

  /* Same arithmetic as kernel_deval() in kernel_hydro.h, including the
   * min/max comparisons of minmax.h, so that host and device agree bit for
   * bit when both use strict IEEE arithmetic. */

  /* Pick the correct branch of the kernel (kernel_poly_index()) */
  const float uc = u < kernel_gamma ? u : kernel_gamma;
  const int temp = (int)(uc * kernel_poly_ivals_over_gamma);
  const int ind = (u >= kernel_gamma) ? kernel_poly_ivals : temp;
  const float *const coeffs =
      &d_kernel_poly_coeffs[ind * (kernel_poly_degree + 1)];

  /* Local variable (exact near the edge of the support) */
  const float t = u - d_kernel_poly_origin[ind];

  /* Horner's scheme for the polynomial and its derivative */
  float w = coeffs[0];
  float dw_dx = 0.f;
  for (int k = 1; k <= kernel_poly_degree; k++) {
    dw_dx = dw_dx * t + w;
    w = w * t + coeffs[k];
  }

  /* Return everything (normalisation already in the coefficients) */
  *W = w > 0.f ? w : 0.f;
  *dW_dx = dw_dx < 0.f ? dw_dx : 0.f;
}

/*Function which compares two floats using int CUDA intrinsics*/
__device__ float atomicMaxFloat(float* addr, float val) {
    // 1. Convert the float bit-pattern to an integer
    int val_as_int = __float_as_int(val);

    // 2. Handle the 'Negative Problem when the lexocographical order fails.
    // If the number is negative, we flip the bits (except the sign bit)
    // to ensure that -5.0 is "smaller" than -2.0 in integer space.
    int transformed = (val_as_int >= 0) ? val_as_int : (0x80000000 - val_as_int);

    // 3. Perform the atomic operation on the transformed integer
    int old_int = atomicMax((int*)addr, transformed);

    // 4. Transform the result back to the original float scale
    int original_old = (old_int >= 0) ? old_int : (0x80000000 - old_int);

    return __int_as_float(original_old);
}
#ifdef __cplusplus
}
#endif

#endif  // DEVICE_FUNCTIONS_CUH
