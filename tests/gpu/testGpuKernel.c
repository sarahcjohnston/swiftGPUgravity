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
 * testGpuKernel: compares the hydro kernel evaluated by the GPU device code
 * with the host kernel_deval()/kernel_eval() on a dense grid of u and at the
 * edges of the kernel's sub-intervals, and checks that the device copies of
 * the kernel tables equal the host tables.
 *
 * The device uses strict IEEE arithmetic (-fmad=false). This file is
 * therefore compiled with strict arithmetic as well (see tests/Makefile.am:
 * no -ffast-math, no FMA contraction), so that host and device kernels agree
 * bit for bit; with -ffast-math the host differs by up to ~8 ulp.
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
#include "hydro_parameters.h"
#include "kernel_hydro.h"

int test_gpu_kernel_eval(const float *u, float *w, float *dw, int n);
int test_gpu_kernel_tables(float *origin, const int n_origin, float *coeffs,
                           const int n_coeffs);
void test_gpu_kernel_constants(float out[11]);
int test_gpu_have_device(void);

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

  /* 100,001 evenly spaced points of u in [0, gamma]; the expansion origins
   * of the sub-intervals (kernel_poly_origin) and their float neighbours;
   * and the points where kernel_poly_index() changes row, (float)b /
   * kernel_poly_ivals_over_gamma for b = 1 .. ivals - 1, with the two floats
   * on either side. */
  const int ngrid = 100001;
  const int norig = 3 * (kernel_poly_ivals + 1);
  const int ntrans = 5 * (kernel_poly_ivals - 1);
  const int n = ngrid + norig + ntrans;
  float *u = (float *)malloc(n * sizeof(float));
  float *w_d = (float *)malloc(n * sizeof(float));
  float *dw_d = (float *)malloc(n * sizeof(float));
  for (int i = 0; i < ngrid; i++)
    u[i] = (float)((double)i / (double)(ngrid - 1) * (double)kernel_gamma);
  for (int b = 0; b <= kernel_poly_ivals; b++) {
    const float ub = kernel_poly_origin[b];
    u[ngrid + 3 * b + 0] = nextafterf(ub, 0.f);
    u[ngrid + 3 * b + 1] = ub;
    u[ngrid + 3 * b + 2] = nextafterf(ub, 2.f * kernel_gamma);
  }
  for (int b = 1; b < kernel_poly_ivals; b++) {
    const float ut = (float)b / kernel_poly_ivals_over_gamma;
    float *ui = &u[ngrid + norig + 5 * (b - 1)];
    ui[2] = ut;
    ui[1] = nextafterf(ut, 0.f);
    ui[0] = nextafterf(ui[1], 0.f);
    ui[3] = nextafterf(ut, 2.f * kernel_gamma);
    ui[4] = nextafterf(ui[3], 2.f * kernel_gamma);
  }

  int fail = 0;

  /* 1. Compare the constants seen by the host compiler and by nvcc's
   * host pass. Do not continue with mismatched kernel configurations. */
  float c[11];
  test_gpu_kernel_constants(c);
  const float host_c[11] = {
      kernel_gamma,
      kernel_constant,
      kernel_gamma2,
      kernel_gamma_inv,
      kernel_gamma_inv_dim,
      kernel_gamma_inv_dim_plus_one,
      const_viscosity_beta,
      hydro_dimension,
      (float)kernel_poly_degree * 100.f + (float)kernel_poly_ivals,
      kernel_poly_ivals_over_gamma,
      kernel_root};
  const char *names[11] = {
      "kernel_gamma",         "kernel_constant",
      "kernel_gamma2",        "kernel_gamma_inv",
      "kernel_gamma_inv_dim", "kernel_gamma_inv_dim_plus_one",
      "const_viscosity_beta", "hydro_dimension",
      "degree*100+ivals",     "kernel_poly_ivals_over_gamma",
      "kernel_root"};
  for (int k = 0; k < 11; k++) {
    const int ok = memcmp(&c[k], &host_c[k], sizeof(float)) == 0;
    printf("constant %-30s nvcc=%.9g host=%.9g %s\n", names[k], c[k], host_c[k],
           ok ? "EQUAL" : "DIFFERENT");
    if (!ok) fail = 1;
  }
  printf("kernel: %s\n", kernel_name);
  if (fail) return 1;

  /* 2. Device versus host */
  if (test_gpu_kernel_eval(u, w_d, dw_d, n)) return 99;

  float w0, dw0;
  kernel_deval(0.f, &w0, &dw0);
  float dw_max = 0.f;
  for (int i = 0; i < n; i++) {
    float w, dw;
    kernel_deval(u[i], &w, &dw);
    dw_max = fmaxf(dw_max, fabsf(dw));
  }
  const float ulp_w = nextafterf(w0, 2.f * w0) - w0;
  const float ulp_dw = nextafterf(dw_max, 2.f * dw_max) - dw_max;
  const float tol_w = 4.f * ulp_w, tol_dw = 4.f * ulp_dw;

  double max_dw = 0., max_ddw = 0., max_dev = 0.;
  int n_bad = 0, n_bitwise = 0;
  for (int i = 0; i < n; i++) {
    float w, dw, we;
    kernel_deval(u[i], &w, &dw);
    kernel_eval(u[i], &we);
    const double e1 = fabs((double)w_d[i] - (double)w);
    const double e2 = fabs((double)dw_d[i] - (double)dw);
    const double e3 = fabs((double)w_d[i] - (double)we);
    if (e1 > max_dw) max_dw = e1;
    if (e2 > max_ddw) max_ddw = e2;
    if (e3 > max_dev) max_dev = e3;
    if (e1 > tol_w || e2 > tol_dw || e3 > tol_w || !isfinite(w_d[i]) ||
        !isfinite(dw_d[i])) {
      if (n_bad < 10)
        printf("MISMATCH u=%.9g device W=%.9g dW=%.9g host W=%.9g dW=%.9g\n",
               u[i], w_d[i], dw_d[i], w, dw);
      n_bad++;
    }
    if (memcmp(&w_d[i], &w, 4) == 0 && memcmp(&dw_d[i], &dw, 4) == 0) {
      n_bitwise++;
    } else if (i - n_bitwise < 5) {
      unsigned int bits[4];
      memcpy(&bits[0], &w_d[i], 4);
      memcpy(&bits[1], &w, 4);
      memcpy(&bits[2], &dw_d[i], 4);
      memcpy(&bits[3], &dw, 4);
      printf(
          "NOT BITWISE i=%d u=%a device W=%08x dW=%08x host W=%08x "
          "dW=%08x\n",
          i, u[i], bits[0], bits[2], bits[1], bits[3]);
    }
  }
  printf("device vs host: n=%d W(0)=%.9g max|dW/du|=%.9g\n", n, w0, dw_max);
  printf("  tolerance: 4 ulp of W(0) = %.3e, 4 ulp of max|dW| = %.3e\n", tol_w,
         tol_dw);
  printf("  max |W_dev - W_host(deval)| = %.3e (%.2f ulp)\n", max_dw,
         max_dw / ulp_w);
  printf("  max |W_dev - W_host(eval)|  = %.3e (%.2f ulp)\n", max_dev,
         max_dev / ulp_w);
  printf("  max |dW_dev - dW_host|      = %.3e (%.2f ulp)\n", max_ddw,
         max_ddw / ulp_dw);
  printf("  bitwise identical points: %d of %d; beyond tolerance: %d\n",
         n_bitwise, n, n_bad);
  if (n_bad) fail = 1;

  /* 3. Device copies of the kernel tables */
  float origin[kernel_poly_ivals + 1];
  float coeffs[(kernel_poly_degree + 1) * (kernel_poly_ivals + 1)];
  const int n_origin = sizeof(origin) / sizeof(float);
  const int n_coeffs = sizeof(coeffs) / sizeof(float);

  /* Simulate a stale host object. Either short buffer must prevent both
   * copies. Keep full storage here so a regression is safe to exercise. */
  for (int i = 0; i < n_origin; i++) origin[i] = -FLT_MAX;
  for (int i = 0; i < n_coeffs; i++) coeffs[i] = -FLT_MAX;
  for (int k = 0; k < 2; k++) {
    const int rc = test_gpu_kernel_tables(origin, n_origin - (k == 0), coeffs,
                                          n_coeffs - (k == 1));
    if (rc == 1) return 99;
    int rejected = rc == 2;
    for (int i = 0; i < n_origin; i++) rejected &= origin[i] == -FLT_MAX;
    for (int i = 0; i < n_coeffs; i++) rejected &= coeffs[i] == -FLT_MAX;
    if (!rejected) {
      fprintf(stderr, "Short table buffer %d was not rejected safely\n", k);
      return 1;
    }
  }
  printf("both short table buffers rejected before copying\n");

  const int tables_err =
      test_gpu_kernel_tables(origin, n_origin, coeffs, n_coeffs);
  if (tables_err == 1) return 99;
  const int tables_ok =
      tables_err == 0 &&
      memcmp(origin, kernel_poly_origin, sizeof(origin)) == 0 &&
      memcmp(coeffs, kernel_poly_coeffs, sizeof(coeffs)) == 0;
  printf("device kernel tables %s the host tables\n",
         tables_ok ? "equal" : "DIFFER FROM");
  if (!tables_ok) fail = 1;

  printf(fail ? "TEST_GPU_KERNEL_FAILED\n" : "TEST_GPU_KERNEL_PASSED\n");
  return fail;
}
