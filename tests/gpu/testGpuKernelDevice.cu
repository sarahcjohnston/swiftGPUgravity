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
 * Device side of testGpuKernel: copies the host kernel tables to the device,
 * evaluates the GPU hydro kernel (d_kernel_deval) on a grid of u and reads the
 * device copies of the tables back.
 */
/* Config parameters. */
#include <config.h>

/* System includes. */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>

/* Local includes. */
#include "cuda/device_functions.cuh"

__global__ void test_kernel_new(const float *u, float *w, float *dw, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d_kernel_deval(u[i], &w[i], &dw[i]);
}

#define CHECK(call)                                                         \
  do {                                                                      \
    const cudaError_t err_ = (call);                                        \
    if (err_ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), \
              __FILE__, __LINE__);                                          \
      return 1;                                                             \
    }                                                                       \
  } while (0)

extern "C" {

/* Returns 1 if at least one CUDA device can be used, 0 if the runtime
 * reports that there is none, and -1 (after printing it) on any other CUDA
 * error, e.g. a driver failure, which must not be reported as a skip. */
int test_gpu_have_device(void) {
  int n = 0;
  const cudaError_t err = cudaGetDeviceCount(&n);
  if (err == cudaErrorNoDevice || (err == cudaSuccess && n == 0)) return 0;
  if (err != cudaSuccess) {
    fprintf(stderr, "cudaGetDeviceCount failed: %s (%d)\n",
            cudaGetErrorString(err), (int)err);
    return -1;
  }
  return 1;
}

/* Copy the host kernel tables to the device, then evaluate the device kernel
 * for n values of u. Returns 0 on success. */
int test_gpu_kernel_eval(const float *u, float *w, float *dw, int n) {
  float *d_u, *d_w, *d_dw;
  CHECK(d_kernel_upload_tables());
  CHECK(cudaMalloc(&d_u, n * sizeof(float)));
  CHECK(cudaMalloc(&d_w, n * sizeof(float)));
  CHECK(cudaMalloc(&d_dw, n * sizeof(float)));
  CHECK(cudaMemcpy(d_u, u, n * sizeof(float), cudaMemcpyHostToDevice));
  const int bs = 128, nb = (n + bs - 1) / bs;
  test_kernel_new<<<nb, bs>>>(d_u, d_w, d_dw, n);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(w, d_w, n * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(dw, d_dw, n * sizeof(float), cudaMemcpyDeviceToHost));
  CHECK(cudaFree(d_u));
  CHECK(cudaFree(d_w));
  CHECK(cudaFree(d_dw));
  return 0;
}

/* The device copies of the kernel tables, read back from constant memory
 * into arrays of n_origin and n_coeffs floats. Returns 0 on success, 1 on a
 * CUDA error and 2, without copying anything, if the tables this object was
 * compiled with do not fit (a kernel different from the host's). */
int test_gpu_kernel_tables(float *origin, const int n_origin, float *coeffs,
                           const int n_coeffs) {
  const size_t n_o = sizeof(kernel_poly_origin) / sizeof(float);
  const size_t n_c = sizeof(kernel_poly_coeffs) / sizeof(float);
  if (n_o != (size_t)n_origin || n_c != (size_t)n_coeffs) return 2;
  CHECK(cudaMemcpyFromSymbol(origin, d_kernel_poly_origin,
                             sizeof(kernel_poly_origin)));
  CHECK(cudaMemcpyFromSymbol(coeffs, d_kernel_poly_coeffs,
                             sizeof(kernel_poly_coeffs)));
  return 0;
}

/* The constants evaluated on the host side of this CUDA translation unit. */
void test_gpu_kernel_constants(float out[11]) {
  out[0] = kernel_gamma;
  out[1] = kernel_constant;
  out[2] = kernel_gamma2;
  out[3] = kernel_gamma_inv;
  out[4] = kernel_gamma_inv_dim;
  out[5] = kernel_gamma_inv_dim_plus_one;
  out[6] = const_viscosity_beta;
  out[7] = hydro_dimension;
  out[8] = (float)kernel_poly_degree * 100.f + (float)kernel_poly_ivals;
  out[9] = kernel_poly_ivals_over_gamma;
  out[10] = kernel_root;
}
}
