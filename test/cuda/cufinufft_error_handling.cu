// Small CUDA C test to exercise deterministic CUFINUFFT error paths.
// Prints concise PASS on success and non-zero exit on mismatch.
#include <stdint.h>
#include <stdio.h>

#include <cuda_runtime.h>
#include <cufinufft.h>
#include <cufinufft/cufinufft_plan_t.hpp> // to read the upsampfac a plan chose
#include <finufft_errors.h>

constexpr int CUFINUFFT_SUCCESS = 0;

static int check_rc(const char *label, int got, int expected, int code) {
  if (got != expected) {
    fprintf(stderr, "%s: expected %d got %d\n", label, expected, got);
    return code;
  }
  return 0;
}

// setpts with no points and free_bytes of device memory left free (0: all of it); a block
// allocated here holds the rest. -1 if that block cannot be allocated.
static int setpts_with_free(cufinufft_plan plan, size_t free_bytes) {
  cudaDeviceSynchronize(); // the memory pool returns what it does not use
  const size_t avail = GpuCapabilities::query(0).available_device_memory();
  void *block        = nullptr;
  if (free_bytes && cudaMalloc(&block, avail - free_bytes) != cudaSuccess) return -1;
  const int ier = cufinufft_setpts(plan, 0, NULL, NULL, NULL, 0, NULL, NULL, NULL);
  cudaFree(block);
  return ier;
}

// Auto upsampfac: each setpts fits it to the free device memory. Returns -1, skipped, if
// the device has under 4 GiB free.
static int memory_checks() {
  const int64_t N[3] = {200, 200, 200};
  if (GpuCapabilities::query(0).available_device_memory() < (4ull << 30)) return -1;
  cufinufft_plan plan;
  int rc = cufinufft_makeplan(1, 3, N, 1, 1, 1e-12, &plan, NULL);
  if (rc) return rc;
  // to read the upsampfac each setpts chose
  const auto *typed = reinterpret_cast<const cufinufft_plan_t<double> *>(plan);

  rc |= check_rc("auto upsampfac, device free", setpts_with_free(plan, 0), 0, 36);
  const double sigma_free = typed->opts.upsampfac;
  rc |= check_rc("auto upsampfac, 1 GiB free", setpts_with_free(plan, 1ull << 30), 0, 37);
  rc |= check_rc("smaller auto upsampfac at 1 GiB free",
                 typed->opts.upsampfac < sigma_free, 1, 38);
  rc |= check_rc("auto upsampfac, 64 MiB free", setpts_with_free(plan, 64ull << 20),
                 FINUFFT_ERR_ALLOC, 39);
  cufinufft_destroy(plan);
  return rc;
}

int main() {
  const int64_t N[3] = {16, 16, 16};
  int rc;

  // Invalid dim -> expect FINUFFT_ERR_DIM_NOTVALID
  cufinufftf_plan fplan = NULL;
  rc                    = cufinufftf_makeplan(1, 0, N, 1, 1, 1e-5f, &fplan, NULL);
  rc                    = check_rc("dim invalid", rc, FINUFFT_ERR_DIM_NOTVALID, 2);
  if (rc) return rc;

  // Invalid type -> expect FINUFFT_ERR_TYPE_NOTVALID
  rc = cufinufftf_makeplan(4, 1, N, 1, 1, 1e-5f, &fplan, NULL);
  rc = check_rc("type invalid", rc, FINUFFT_ERR_TYPE_NOTVALID, 3);
  if (rc) return rc;

  // Invalid ntrans -> expect FINUFFT_ERR_NTRANS_NOTVALID
  rc = cufinufftf_makeplan(1, 1, N, 1, 0, 1e-5f, &fplan, NULL);
  rc = check_rc("ntrans invalid", rc, FINUFFT_ERR_NTRANS_NOTVALID, 4);
  if (rc) return rc;

  // Negative nmodes -> expect FINUFFT_ERR_NDATA_NOTVALID
  const int64_t Nbad[3] = {-1, 1, 1};
  rc                    = cufinufftf_makeplan(1, 1, Nbad, 1, 1, 1e-5f, &fplan, NULL);
  rc                    = check_rc("nmodes invalid", rc, FINUFFT_ERR_NDATA_NOTVALID, 5);
  if (rc) return rc;

  // Negative gpu_maxbatchsize -> expect FINUFFT_ERR_INVALID_ARGUMENT.
  // 0 means auto and > 0 is a request; negative has no meaning.
  cufinufft_opts opts;
  cufinufft_default_opts(&opts);
  opts.gpu_maxbatchsize = -1;
  rc = cufinufftf_makeplan(1, 2, N, 1, 4, 1e-5f, &fplan, &opts);
  rc = check_rc("gpu_maxbatchsize negative", rc, FINUFFT_ERR_INVALID_ARGUMENT, 9);
  if (rc) return rc;

  // Upsamp too small -> expect FINUFFT_ERR_UPSAMPFAC_TOO_SMALL
  cufinufft_default_opts(&opts);
  opts.upsampfac = 0.9;
  rc             = cufinufftf_makeplan(1, 2, N, 1, 1, 1e-5f, &fplan, &opts);
  rc = check_rc("upsampfac too small", rc, FINUFFT_ERR_UPSAMPFAC_TOO_SMALL, 6);
  if (rc) return rc;

  // Insufficient shared memory in 3D: huge binsizes -> expect
  // FINUFFT_ERR_INSUFFICIENT_SHMEM (upsampfac locked, so makeplan sets the bins)
  cufinufft_default_opts(&opts);
  opts.upsampfac    = 2.0;
  opts.gpu_method   = 2; // subproblem method uses shared memory
  opts.gpu_binsizex = 1024;
  opts.gpu_binsizey = 1024;
  opts.gpu_binsizez = 1024;
  rc                = cufinufftf_makeplan(1, 3, N, 1, 1, 1e-5f, &fplan, &opts);
  rc = check_rc("insufficient shmem", rc, FINUFFT_ERR_INSUFFICIENT_SHMEM, 8);
  if (rc) return rc;

  // Negative gpu_(o)binsize* -> expect FINUFFT_ERR_BINSIZE_NOTVALID for each method
  int *const binsizes[] = {&opts.gpu_binsizex,  &opts.gpu_binsizey,  &opts.gpu_binsizez,
                           &opts.gpu_obinsizex, &opts.gpu_obinsizey, &opts.gpu_obinsizez};
  for (const int method : {0, 1, 2, 3, 4})
    for (int i = 0; i < 6; ++i) {
      cufinufft_default_opts(&opts);
      opts.gpu_method = method;
      *binsizes[i]    = -1;
      char label[64];
      snprintf(label, sizeof label, "negative binsize %d, method %d", i, method);
      rc |= check_rc(label, cufinufftf_makeplan(1, 3, N, 1, 1, 1e-5f, &fplan, &opts),
                     FINUFFT_ERR_BINSIZE_NOTVALID, 10);
    }

  // Invalid gpu_method -> expect FINUFFT_ERR_METHOD_NOTVALID
  cufinufft_default_opts(&opts);
  opts.gpu_method = 5;
  rc |= check_rc("gpu_method invalid",
                 cufinufftf_makeplan(1, 3, N, 1, 1, 1e-5f, &fplan, &opts),
                 FINUFFT_ERR_METHOD_NOTVALID, 11);
  if (rc) return rc;

  // Destroy null -> expect FINUFFT_ERR_PLAN_NOTVALID
  rc = cufinufft_destroy(NULL);
  rc = check_rc("destroy null", rc, FINUFFT_ERR_PLAN_NOTVALID, 21);
  if (rc) return rc;

  // Type 3 invalid argument -> expect FINUFFT_ERR_INVALID_ARGUMENT
  rc = cufinufftf_makeplan(3, 1, N, 1, 1, 1e-5f, &fplan, NULL);
  rc = check_rc("makeplan type3", rc, CUFINUFFT_SUCCESS, 22);
  if (rc) return rc;
  rc = cufinufftf_setpts(fplan, 1, NULL, NULL, NULL, 1, NULL, NULL, NULL);
  rc = check_rc("type3 invalid argument", rc, FINUFFT_ERR_INVALID_ARGUMENT, 23);
  cufinufftf_destroy(fplan);
  if (rc) return rc;

  // Type 3 invalid N -> expect FINUFFT_ERR_NUM_NU_PTS_INVALID
  rc = cufinufftf_makeplan(3, 1, N, 1, 1, 1e-5f, &fplan, NULL);
  rc = check_rc("makeplan type3 (N invalid)", rc, CUFINUFFT_SUCCESS, 24);
  if (rc) return rc;
  rc = cufinufftf_setpts(fplan, 1, NULL, NULL, NULL, -1, NULL, NULL, NULL);
  rc = check_rc("type3 N invalid", rc, FINUFFT_ERR_NUM_NU_PTS_INVALID, 25);
  cufinufftf_destroy(fplan);
  if (rc) return rc;

  // M < 0 or > INT32_MAX -> expect FINUFFT_ERR_NUM_NU_PTS_INVALID (matches CPU)
  rc = cufinufftf_makeplan(1, 1, N, 1, 1, 1e-5f, &fplan, NULL);
  rc = check_rc("makeplan (M invalid)", rc, CUFINUFFT_SUCCESS, 26);
  if (rc) return rc;
  rc = cufinufftf_setpts(fplan, -1, NULL, NULL, NULL, 0, NULL, NULL, NULL);
  rc = check_rc("setpts M negative", rc, FINUFFT_ERR_NUM_NU_PTS_INVALID, 27);
  if (rc) return rc;
  rc = cufinufftf_setpts(fplan, (int64_t)INT32_MAX + 1, NULL, NULL, NULL, 0, NULL, NULL,
                         NULL);
  rc = check_rc("setpts M huge", rc, FINUFFT_ERR_NUM_NU_PTS_INVALID, 28);
  cufinufftf_destroy(fplan);
  if (rc) return rc;
  rc = cufinufftf1d1(-1, NULL, NULL, 1, 1e-5f, 16, NULL, NULL);
  rc = check_rc("1d1 M negative", rc, FINUFFT_ERR_NUM_NU_PTS_INVALID, 29);
  if (rc) return rc;
  rc = cufinufftf1d1((int64_t)1e16, NULL, NULL, 1, 1e-5f, 16, NULL, NULL);
  rc = check_rc("1d1 M huge", rc, FINUFFT_ERR_NUM_NU_PTS_INVALID, 30);
  if (rc) return rc;
  rc = cufinufftf1d3(1, NULL, NULL, 1, 1e-5f, (int64_t)1e16, NULL, NULL, NULL);
  rc = check_rc("1d3 nk huge", rc, FINUFFT_ERR_NUM_NU_PTS_INVALID, 31);
  if (rc) return rc;

  // tol below eps_mach -> expect FINUFFT_ERR_TOL_TOO_SMALL
  rc |= check_rc("tol below eps_mach, float, auto upsampfac",
                 cufinufftf_makeplan(1, 1, N, 1, 1, 1e-8f, &fplan, NULL),
                 FINUFFT_ERR_TOL_TOO_SMALL, 32);
  // a locked upsampfac too low for tol -> expect FINUFFT_ERR_TOL_TOO_SMALL at setpts
  cufinufft_plan dplan = NULL;
  cufinufft_default_opts(&opts);
  opts.upsampfac = 1.25;
  rc |= check_rc("locked 1.25 at tol 1e-12, makeplan",
                 cufinufft_makeplan(1, 1, N, 1, 1, 1e-12, &dplan, &opts), 0, 34);
  rc |= check_rc("locked 1.25 at tol 1e-12, setpts",
                 cufinufft_setpts(dplan, 0, NULL, NULL, NULL, 0, NULL, NULL, NULL),
                 FINUFFT_ERR_TOL_TOO_SMALL, 35);
  cufinufft_destroy(dplan);
  if (rc) return rc;

  rc = memory_checks();
  if (rc > 0) return rc;
  if (rc < 0) printf("memory-pressure checks skipped: too little device memory\n");

  printf("cufinufft_error_handling: PASS\n");
  return 0;
}
