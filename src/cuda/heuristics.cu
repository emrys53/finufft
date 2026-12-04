// GPU bin-size heuristics, derived from device attributes (L2, bus width, shared
// memory) rather than per-architecture tables. Owns the shared-memory accounting
// used to validate that a chosen bin/np combination fits.

#include <algorithm>
#include <array>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include <cuda.h>

#include <cufinufft/contrib/helper_cuda.h>
#include <cufinufft/heuristics.hpp>
#include <cufinufft/spreadinterp.hpp>
#include <cufinufft/utils.hpp>
#include <finufft_common/kernel.h>

// GpuCapabilities member declared in types.hpp; defined here to keep <cstdio>
// out of the header.
void GpuCapabilities::print_classification(int debug_level) const {
  if (debug_level < 2) return;

  // Only for the name; every other field comes from cudaDeviceGetAttribute.
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, device_id);
  printf("[cufinufft] GPU Classification:\n");
  printf("  Name: %s\n", prop.name);
  printf("  Compute Capability: %d.%d\n", cc_major, cc_minor);
  printf("  Multiprocessor Count: %d SMs\n", multiprocessor_count);
  printf("  Shared Memory:\n");
  printf("    Per-block (opt-in): %.1f KB\n", max_smem_per_block_optin / 1024.0);
  printf("    Per-SM: %.1f KB\n", max_smem_per_sm / 1024.0);
  printf("  Occupancy:\n");
  printf("    Max warps/SM: %d\n", max_warps_per_sm());
  printf("    Max threads/SM: %d\n", max_threads_per_sm);
  printf("  L2: %.1f MB\n", l2_cache_size / 1048576.0);
  printf("  Memory bus: %d-bit (%s)\n", memory_bus_width,
         wide_memory_bus() ? "wide" : "narrow");
}

std::size_t GpuCapabilities::available_device_memory() const {
  DeviceSwitcher switcher(device_id); // cudaMemGetInfo reads the current device
  std::size_t free  = 0;
  std::size_t total = 0;
  checkCudaErrors(cudaMemGetInfo(&free, &total));
  std::size_t avail = free;
  if (memory_pools_supported) {
    cudaMemPool_t pool;
    cuuint64_t reserved = 0;
    cuuint64_t used     = 0;
    checkCudaErrors(cudaDeviceGetMemPool(&pool, device_id));
    checkCudaErrors(
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    checkCudaErrors(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
    avail += reserved - used;
  }
  return avail;
}

namespace cufinufft {
namespace common {
using std::max;

template<typename T> std::size_t shared_memory_per_point(int dim, int ns) {
  return ns * sizeof(T) * dim       // kernel evaluations
         + sizeof(int) * dim        // indexes
         + sizeof(cuda_complex<T>); // strength
}
template std::size_t shared_memory_per_point<float>(int dim, int ns);
template std::size_t shared_memory_per_point<double>(int dim, int ns);

// Marco: 4/18/25 not 100% happy of having np here, but the alternatives seem worse to me
template<typename T>
std::size_t shared_memory_required(int dim, int ns, int bin_size_x, int bin_size_y,
                                   int bin_size_z, int np) {
  const auto shmem_per_point = shared_memory_per_point<T>(dim, ns);
  const int ns_2             = (ns + 1) / 2;
  std::size_t grid_size      = bin_size_x + 2 * ns_2;
  if (dim > 1) grid_size *= bin_size_y + 2 * ns_2;
  if (dim > 2) grid_size *= bin_size_z + 2 * ns_2;
  return grid_size * sizeof(cuda_complex<T>) + shmem_per_point * np;
}
template std::size_t shared_memory_required<float>(
    int dim, int ns, int bin_size_x, int bin_size_y, int bin_size_z, int np);
template std::size_t shared_memory_required<double>(
    int dim, int ns, int bin_size_x, int bin_size_y, int bin_size_z, int np);

// Largest r with r^dim <= value. std::pow alone is short by one ulp on exact powers
// (pow(64, 1/3.) < 4 in IEEE 754), so retry the next integer.
static int integer_root(double value, int dim) {
  // std::pow of a negative value is NaN, and NaN-to-int is UB
  if (value < 1) return 0;
  auto r = int(std::floor(std::pow(value, 1.0 / dim)));
  // successor in int64: r + 1 overflows int at value = INT_MAX
  if (std::pow(double(std::int64_t(r) + 1), dim) <= value) ++r;
  return r;
}

// Function to find bin_size_x == bin_size_y
// where bin_size_x * bin_size_y * bin_size_z < mem_size
template<typename T> int find_bin_size(std::size_t mem_size, int dim, int ns) {
  const auto elements        = mem_size / sizeof(cuda_complex<T>);
  const auto padded_bin_size = integer_root(double(elements), dim);
  const auto bin_size        = padded_bin_size - 2 * ((ns + 1) / 2);
  return bin_size;
}

template<typename T>
void cufinufft_setup_binsize(const GpuCapabilities &gpu, int type, int ns, int dim,
                             const CUFINUFFT_BIGINT *mstu, cufinufft_opts *opts) {
  const int shmem_limit = gpu.max_smem_per_block_optin;
  const int shmem_per_pt = static_cast<int>(shared_memory_per_point<T>(dim, ns));

  gpu.print_classification(opts->debug);

  auto set_bins = [&](int bin) {
    if (opts->gpu_binsizex == 0) opts->gpu_binsizex = bin;
    if (opts->gpu_binsizey == 0) opts->gpu_binsizey = (dim >= 2) ? bin : 1;
    if (opts->gpu_binsizez == 0) opts->gpu_binsizez = (dim >= 3) ? bin : 1;
  };

  auto validate_fit = [&](int np) {
    size_t need = shared_memory_required<T>(dim, ns, opts->gpu_binsizex,
                                            opts->gpu_binsizey, opts->gpu_binsizez, np);
    if (need > static_cast<size_t>(shmem_limit)) {
      throw std::runtime_error("[cufinufft] Config exceeds " +
                               std::to_string(shmem_limit) + " bytes available (needs " +
                               std::to_string(need) + " bytes)");
    }
  };

  auto debug_print = [&](int method, int np, const char *note) {
    if (opts->debug < 1) return;
    printf("[cufinufft] Method %d: dim=%d, ns=%d, bin=%dx%dx%d", method, dim, ns,
           opts->gpu_binsizex, opts->gpu_binsizey, opts->gpu_binsizez);
    if (np > 0) printf(", np=%d", np);
    if (note[0]) printf(" %s", note);
    printf("\n");
    if (opts->debug >= 2) {
      size_t use = shared_memory_required<T>(dim, ns, opts->gpu_binsizex,
                                             opts->gpu_binsizey, opts->gpu_binsizez, np);
      printf("  Shmem: %zu/%d bytes (%.1f%%)\n", use, shmem_limit,
             100.0 * use / shmem_limit);
    }
  };

  switch (opts->gpu_method) {
  case 1: {
    // The GM kernel stages no tile in shared memory; the bin width only sets setpts'
    // sort granularity, which trades locality of the scattered grid atomics (small
    // bins) against their spread over L2 sectors (large bins). bin = nf makes one bin
    // per dim and skips the sort entirely.

    // Fine grid per dim; type 3's outer plan and unset modes leave it unknown.
    std::array<CUFINUFFT_BIGINT, 3> nf{1, 1, 1};
    bool known = type != 3;
    for (int d = 0; known && d < dim; ++d) {
      known = mstu[d] > 0;
      // fine_grid_len is the plan's next235 rule: nf[d] is the exact fine-grid length.
      if (opts->gpu_spreadinterponly)
        nf[d] = mstu[d];
      else
        nf[d] = CUFINUFFT_BIGINT(
            finufft::common::fine_grid_len(opts->upsampfac, mstu[d], ns));
    }

    // Halvings per dim, bin = ceil(nf / 2^shift); none selects the pre-#807 fixed bins.
    std::optional<int> shift;
    const auto cells  = std::int64_t(nf[0]) * nf[1] * nf[2];
    const auto budget = gpu.l2_complex_budget<T>();
    const bool wide   = gpu.wide_memory_bus();
    if (known) {
      if (type == 2) {
        // t2 gather reads the grid through the texture path: 1D never wants a sort, 2D
        // only pays once the grid leaves ~2 budgets, 3D always sorts.
        if (dim == 1 || (dim == 2 && cells <= 2 * budget)) shift = 0;
      } else if (cells <= ((wide || dim == 1) ? 2 * budget : budget)) {
        // t1 scatter keeps one bin while the grid stays L2-resident: 2 budgets on
        // wide-bus parts and in 1D, 1 budget on 384-bit GDDR.
        shift = 0;
      } else if (dim > 1) {
        // Then halve per dim while each 2^(k*dim) tile still fits K, inside a per-dim
        // spill band. K: 1 budget on Hopper/Blackwell, 1/2 on split-L2 sm_80 and GDDR.
        const std::int64_t tile_cap = (wide && gpu.cc_major != 8) ? budget : budget / 2;
        // Band edges: where the halved bins stopped beating the fixed bins in the sweep.
        const std::int64_t band     = [&] {
          if (dim == 2 && wide) return std::numeric_limits<std::int64_t>::max();
          if (dim == 2) return 4 * budget;
          if (wide) return 8 * budget;
          return 2 * budget;
        }();
        if (cells <= band)
          for (int k = 1; k <= 2 && !shift; ++k)
            if ((cells >> (k * dim)) <= tile_cap) shift = k;
      }
    }

    if (shift) {
      const auto halved = [&](int d) {
        const auto v = (nf[d] + (CUFINUFFT_BIGINT(1) << *shift) - 1) >> *shift;
        return int(std::clamp<CUFINUFFT_BIGINT>(v, 1, std::numeric_limits<int>::max()));
      };
      if (opts->gpu_binsizex == 0) opts->gpu_binsizex = halved(0);
      if (opts->gpu_binsizey == 0) opts->gpu_binsizey = dim >= 2 ? halved(1) : 1;
      if (opts->gpu_binsizez == 0) opts->gpu_binsizez = dim >= 3 ? halved(2) : 1;
    } else
      set_bins(dim == 1 ? 1024 : dim == 2 ? 40 : 8);
    debug_print(1, 0, "");
    break;
  }

  case 2: {
    // One subproblem is one block's batch of <= maxsubprobsize points, so size the
    // bin to fill a subproblem at the ~1 point/cell design density: bin^dim = msub,
    // capped by the largest padded tile that fits shared memory. Dense f64 3D on
    // large-smem parts wants a smaller bin, but its optimum is device-jagged and
    // method 3 serves those cells faster, so no table is worth reintroducing.
    if (opts->gpu_maxsubprobsize < 1)
      throw std::runtime_error("[cufinufft] Invalid gpu_maxsubprobsize (" +
                               std::to_string(opts->gpu_maxsubprobsize) +
                               ") for Method 2.");
    const int bin = std::min(integer_root(double(opts->gpu_maxsubprobsize), dim),
                             find_bin_size<T>(shmem_limit, dim, ns));
    if (bin < 1)
      throw std::runtime_error("[cufinufft] Insufficient shmem for Method 2 (ns=" +
                               std::to_string(ns) + "). Try Method 1.");
    set_bins(bin);
    validate_fit(0);
    debug_print(2, 0, "");
    break;
  }

  case 3: {
    const bool user_np  = (opts->gpu_np != 0);
    const bool user_bin = (opts->gpu_binsizex | opts->gpu_binsizey | opts->gpu_binsizez);

    // Points the derived pick stages per batch: one warp. Larger np costs shared
    // memory and occupancy without adding work. The tile is capped against the
    // memory left after them, not against the whole limit, because the block
    // allocates tile + derived_np * shmem_per_pt.
    constexpr int derived_np = 32;

    // The bin response is a broad valley: its lower edge (halo amplification,
    // (1+2*ceil(ns/2)/bin)^dim work per point) is device-independent, its upper edge
    // (resident blocks/SM = smem/tile) only rises with more shared memory. A
    // low-valley pick therefore transfers across devices: bin 256/16/6, capped by the
    // largest tile that fits.
    const auto valley_bin    = [&] {
      const int target = [&] {
        if (dim == 1) return 256;
        if (dim == 2) return 16;
        return 6;
      }();
      const int tile_mem = std::max(0, shmem_limit - derived_np * shmem_per_pt);
      return std::min(target, find_bin_size<T>(tile_mem, dim, ns));
    };

    const char *note = "";
    if (user_np && !user_bin) {
      const int avail = shmem_limit - opts->gpu_np * shmem_per_pt;
      if (avail <= 0)
        throw std::runtime_error(
            "[cufinufft] gpu_np=" + std::to_string(opts->gpu_np) + " too large");
      set_bins(find_bin_size<T>(avail, dim, ns));
      note = "(user np)";
    } else if (user_bin) {
      // The bin-size guard rejects a 0 dim: fill the unset dims with the derived pick.
      set_bins(std::max(1, valley_bin()));
      if (!user_np) { // fill the shared memory left after the tile
        const int rem = shmem_limit - int(shared_memory_required<T>(
                                          dim, ns, opts->gpu_binsizex, opts->gpu_binsizey,
                                          opts->gpu_binsizez, 0));
        if (rem < shmem_per_pt * 16)
          throw std::runtime_error("[cufinufft] User bin too large (no room for np≥16)");
        opts->gpu_np = std::max(16, (rem / shmem_per_pt) & ~15);
      }
      note = user_np ? "(user)" : "(user bin)";
    } else {
      const int bin = valley_bin();
      if (bin < 1)
        throw std::runtime_error("[cufinufft] Insufficient shmem for Method 3 (ns=" +
                                 std::to_string(ns) + "). Try Method 1.");
      set_bins(bin);
      opts->gpu_np = derived_np;
    }
    validate_fit(opts->gpu_np);
    debug_print(3, opts->gpu_np, note);
    break;
  }

  case 4:
    if (opts->gpu_obinsizex == 0) opts->gpu_obinsizex = 8;
    if (opts->gpu_obinsizey == 0) opts->gpu_obinsizey = 8;
    if (opts->gpu_obinsizez == 0) opts->gpu_obinsizez = 8;
    if (opts->gpu_binsizex == 0) opts->gpu_binsizex = 4;
    if (opts->gpu_binsizey == 0) opts->gpu_binsizey = 4;
    if (opts->gpu_binsizez == 0) opts->gpu_binsizez = 4;
    break;

  default:
    throw std::runtime_error(
        "[cufinufft] Invalid gpu_method=" + std::to_string(opts->gpu_method));
  }

  if (opts->gpu_binsizex < 1 || opts->gpu_binsizey < 1 || opts->gpu_binsizez < 1)
    throw std::runtime_error(
        "[cufinufft] BUG: Invalid bin sizes (method=" + std::to_string(opts->gpu_method) +
        ", ns=" + std::to_string(ns) + ")");
}

template<typename T>
int choose_batchsize(const GpuCapabilities &gpu, const cufinufft_opts &opts, int ntransf,
                     std::int64_t nf) {
  // Cap at ntransf: a larger batch would make cuFFT transform grids that are then
  // discarded.
  if (opts.gpu_maxbatchsize) return std::min(opts.gpu_maxbatchsize, ntransf);

  // No FFT to amortize a batch against, so it would only widen the working set. For a
  // type 3's outer plan it would also evict the L2 that the inner type-2's FFT needs.
  // Timings: https://github.com/flatironinstitute/finufft/pull/873
  if (opts.gpu_spreadinterponly) return 1;

  // Keep nf*batchsize inside the L2 budget, up to 32 to fill the SMs at small nf. Past
  // the budget a batch only adds FFT work the grid cannot hold. Multi-GPU timings:
  // https://github.com/flatironinstitute/finufft/pull/873
  const std::int64_t l2_elems = gpu.l2_complex_budget<T>();
  const int cap = int(std::clamp<std::int64_t>(l2_elems / nf, 1, std::min(ntransf, 32)));

  // Spread out the batches evenly: the cuFFT plan is fixed at batchsize, and cufft_ex has
  // no per-call count, so the last batch always transforms batchsize grids even when only
  // blksize of them hold data. ntransf=9 with cap 8 would do 2x8 grid FFTs for 9
  // transforms; balancing gives 2x5 instead. Never above cap, so the L2 bound still
  // holds.
  const int nbatch = 1 + (ntransf - 1) / cap;
  return 1 + (ntransf - 1) / nbatch;
}

template void cufinufft_setup_binsize<float>(const GpuCapabilities &, int type, int ns,
                                             int dim, const CUFINUFFT_BIGINT *mstu,
                                             cufinufft_opts *opts);
template void cufinufft_setup_binsize<double>(const GpuCapabilities &, int type, int ns,
                                              int dim, const CUFINUFFT_BIGINT *mstu,
                                              cufinufft_opts *opts);
template int choose_batchsize<float>(const GpuCapabilities &, const cufinufft_opts &, int,
                                     std::int64_t);
template int choose_batchsize<double>(const GpuCapabilities &, const cufinufft_opts &,
                                      int, std::int64_t);
} // namespace common
} // namespace cufinufft

template<typename T> std::size_t cufinufft_plan_t<T>::shared_memory_required() const {
  return cufinufft::common::shared_memory_required<T>(
      dim, spopts.nspread, chosen.gpu_binsizes[0], chosen.gpu_binsizes[1],
      chosen.gpu_binsizes[2], chosen.gpu_np);
}
template std::size_t cufinufft_plan_t<float>::shared_memory_required() const;
template std::size_t cufinufft_plan_t<double>::shared_memory_required() const;

namespace {

// How much of the free device memory a plan may fill; the rest covers what it cannot
// count: arrays the caller allocates after setpts, scratch, other users of the device.
constexpr double MAX_MEMORY_FILL = 0.9;

// The cells of grid nf, or MAX_NF + 1 past MAX_NF (checked before each product), which
// the callers' check against MAX_NF refuses.
std::size_t grid_cells(int dim, const std::array<std::int64_t, 3> &nf) {
  std::size_t cells = 1;
  for (int idim = 0; idim < dim; ++idim) {
    if (static_cast<std::size_t>(nf[idim]) > MAX_NF / cells)
      return static_cast<std::size_t>(MAX_NF) + 1;
    cells *= static_cast<std::size_t>(nf[idim]);
  }
  return cells;
}

// cuFFT's work area for batch fine grids nf. cuFFT documents at most 8 copies of the
// grids; measured, it is nothing or one copy, depending on the grid size. Asking cuFFT
// takes milliseconds, so it is asked only when the documented worst case does not fit in
// room, the bytes the budget leaves for the work area. The caller has checked nf's
// product with grid_cells.
template<typename T>
std::size_t cufft_work_bytes(int dim, const std::array<std::int64_t, 3> &nf,
                             std::size_t batch, std::size_t room) {
  const std::size_t cells = static_cast<std::size_t>(nf[0] * nf[1] * nf[2]);
  const std::size_t grids = cells * batch * sizeof(cuda_complex<T>);
  // https://docs.nvidia.com/cuda/archive/12.8.0/cufft/index.html#fourier-transform-setup
  const std::size_t worst = 8 * grids; // cuFFT's documented worst case
  if (worst <= room) return worst;     // fits whatever cuFFT needs

  int n[3];
  for (int idim = 0; idim < dim; ++idim) n[idim] = static_cast<int>(nf[dim - idim - 1]);
  const int dist   = static_cast<int>(cells);
  std::size_t work = worst; // the worst case if cuFFT cannot tell

  cufftHandle handle;
  if (cufftCreate(&handle) == CUFFT_SUCCESS) {
    if (cufftGetSizeMany(handle, dim, n, n, 1, dist, n, 1, dist, cufft_type<T>(),
                         static_cast<int>(batch), &work) != CUFFT_SUCCESS)
      work = worst;
    cufftDestroy(handle);
  }
  return work;
}

} // namespace

// Peak device bytes of the plan at upsampfac sigma with nj points, exact where that
// decides the fit in budget. Nothing if the library would refuse the plan (MAX_NF, or the
// inner type 2's check_sigma).
template<typename T>
std::optional<std::size_t> cufinufft_plan_t<T>::estimate_plan_device_bytes(
    double sigma, int nj, std::size_t budget) const {
  const int ns = finufft::kernel::kernel_ns_at_sigma(tol, dim, type, sigma,
                                                     std::is_same_v<T, float>);
  return type == 3 ? bytes_type3(ns, sigma, nj, budget)
                   : bytes_type12(ns, sigma, nj, budget);
}
template std::optional<std::size_t> cufinufft_plan_t<float>::estimate_plan_device_bytes(
    double, int, std::size_t) const;
template std::optional<std::size_t> cufinufft_plan_t<double>::estimate_plan_device_bytes(
    double, int, std::size_t) const;

// Types 1 and 2: the fine grids, cuFFT's work area and the sort indices of the points.
// Not counted: the bin and subproblem arrays and fwkerhalf, which the memory past
// MAX_MEMORY_FILL covers, and what gpu_method 4 adds (ghost copies of the points, a grid
// rounded to its bins).
template<typename T>
std::optional<std::size_t> cufinufft_plan_t<T>::bytes_type12(int ns, double sigma, int nj,
                                                             std::size_t budget) const {
  using namespace cufinufft::common;
  const std::size_t index_bytes = 2 * sizeof(int) * nj; // sortidx, idxnupts
  if (opts.gpu_spreadinterponly) return index_bytes; // the caller's arrays are the grid

  std::array<std::int64_t, 3> nf{1, 1, 1};
  for (int idim = 0; idim < dim; ++idim)
    nf[idim] = finufft::common::fine_grid_len(sigma, mstu[idim], ns);
  const std::size_t cells = grid_cells(dim, nf);

  const std::size_t batch =
      choose_batchsize<T>(gpu, opts, ntransf, static_cast<std::int64_t>(cells));
  if (cells > MAX_NF / batch) return std::nullopt;

  const std::size_t grid_bytes           = cells * batch * sizeof(cuda_complex<T>);
  const std::size_t grid_and_point_bytes = index_bytes + grid_bytes;

  // does not fit: no need to ask cuFFT
  if (grid_and_point_bytes > budget) return grid_and_point_bytes;
  return grid_and_point_bytes +
         cufft_work_bytes<T>(dim, nf, batch, budget - grid_and_point_bytes);
}

// Type 3: the two grids, cuFFT's work area, and for each source and each target its
// coordinates, phase and sort indices. nf is the outer grid the sources are spread to.
// The suffix 2 marks the inner type 2, whose modes are that grid.
template<typename T>
std::optional<std::size_t> cufinufft_plan_t<T>::bytes_type3(int ns, double sigma, int nj,
                                                            std::size_t budget) const {
  using namespace finufft::common;
  using namespace finufft::kernel;
  using namespace cufinufft::common;
  constexpr double eps_mach = std::numeric_limits<T>::epsilon();
  const double sigma2       = inner_upsampfac();
  const int ns2 = kernel_ns_at_sigma(tol, dim, 2, sigma2, std::is_same_v<T, float>);

  std::array<std::int64_t, 3> nf{1, 1, 1};
  std::array<std::int64_t, 3> nf2{1, 1, 1};
  for (int idim = 0; idim < dim; ++idim) {
    nf[idim] = std::get<0>(
        nhg_type3(sigma, type3_params.X[idim], type3_params.S[idim], ns, MAX_NF));
    nf2[idim] = fine_grid_len(sigma2, nf[idim], ns2);
  }
  const std::size_t cells  = grid_cells(dim, nf);
  const std::size_t cells2 = grid_cells(dim, nf2);

  // the inner type 2's check_sigma would refuse
  if (!sigma_meets_tol(tol, dim, 2, ns2, sigma2, mode_diagonal(dim, nf), eps_mach))
    return std::nullopt;

  const std::size_t batch =
      choose_batchsize<T>(gpu, opts, ntransf, static_cast<std::int64_t>(cells));
  if (std::max(cells, cells2) > MAX_NF / batch) return std::nullopt;

  // kxyzp for the nj sources, STUp for the N targets
  const std::size_t coordinate_bytes = dim * sizeof(T) * nj + dim * sizeof(T) * N;
  // prephase for the sources, deconv for the targets
  const std::size_t phase_bytes =
      sizeof(cuda_complex<T>) * nj + sizeof(cuda_complex<T>) * N;
  // sortidx, idxnupts: the outer plan's for the sources, the inner plan's for the targets
  const std::size_t index_bytes      = 2 * sizeof(int) * nj + 2 * sizeof(int) * N;
  const std::size_t outer_grid_bytes = cells * batch * sizeof(cuda_complex<T>);
  const std::size_t inner_grid_bytes = cells2 * batch * sizeof(cuda_complex<T>);
  // CpBatch is max(nj, inner fine grid) per transform and serves as that grid: here only
  // the part beyond it
  const std::size_t cp_batch_bytes = static_cast<std::size_t>(nj) > cells2
                                         ? (nj - cells2) * batch * sizeof(cuda_complex<T>)
                                         : 0;
  const std::size_t grid_and_point_bytes = coordinate_bytes + phase_bytes + index_bytes +
                                           outer_grid_bytes + inner_grid_bytes +
                                           cp_batch_bytes;
  // does not fit: no need to ask cuFFT
  if (grid_and_point_bytes > budget) return grid_and_point_bytes;
  return grid_and_point_bytes +
         cufft_work_bytes<T>(dim, nf2, batch, budget - grid_and_point_bytes);
}

// Device bytes this plan holds now in its cuFFT work area and in the arrays the estimate
// counts, which the coming setpts reuses or releases. A type 3 has released its inner
// plan before the choice, so that memory is already free.
template<typename T> std::size_t cufinufft_plan_t<T>::device_bytes_held() const {
  std::size_t work = 0;
  if (fftplan) cufftGetSize(fftplan.get(), &work);
  const std::size_t index_bytes =
      (sortidx.capacity() + idxnupts.capacity()) * sizeof(int);
  const std::size_t phase_bytes =
      (prephase.capacity() + deconv.capacity()) * sizeof(cuda_complex<T>);
  std::size_t coordinate_bytes = 0;
  for (int idim = 0; idim < dim; ++idim)
    coordinate_bytes += (kxyzp[idim].capacity() + STUp[idim].capacity()) * sizeof(T);
  return work + index_bytes + phase_bytes + coordinate_bytes;
}
template std::size_t cufinufft_plan_t<float>::device_bytes_held() const;
template std::size_t cufinufft_plan_t<double>::device_bytes_held() const;

// The auto upsampfac candidate for width ns: the smallest sigma in [MIN_AUTO_UPSAMPFAC,
// MAX_AUTO_UPSAMPFAC] at which ns meets tol, plus UPSAMPFAC_EDGE_PAD. Nothing if none, or
// if the float cap would give the plan a narrower width that misses tol there.
template<typename T>
std::optional<double> cufinufft_plan_t<T>::auto_sigma_for_ns(int transform_type,
                                                             int ns) const {
  using namespace finufft::common;
  using namespace finufft::kernel;
  constexpr double eps_mach = std::numeric_limits<T>::epsilon();
  const double sigma_ns     = std::max(
      min_sigma_for_tol(tol, dim, transform_type, ns, eps_mach), MIN_AUTO_UPSAMPFAC);
  if (sigma_ns > MAX_AUTO_UPSAMPFAC) return std::nullopt; // also if infinity
  const double sigma = sigma_ns + UPSAMPFAC_EDGE_PAD;
  const int ns_plan =
      kernel_ns_at_sigma(tol, dim, transform_type, sigma, std::is_same_v<T, float>);
  if (sigma < min_sigma_for_tol(tol, dim, transform_type, ns_plan, eps_mach))
    return std::nullopt;
  return sigma;
}
template std::optional<double> cufinufft_plan_t<float>::auto_sigma_for_ns(int, int) const;
template std::optional<double> cufinufft_plan_t<double>::auto_sigma_for_ns(int,
                                                                           int) const;

// setpts, auto upsampfac: the narrowest kernel whose plan fits in MAX_MEMORY_FILL of the
// free memory plus what this plan holds. MAX_AUTO_UPSAMPFAC if no sigma meets tol, the
// first sigma if the library refuses every one, FINUFFT_ERR_ALLOC if none fits.
template<typename T> double cufinufft_plan_t<T>::best_sigma_for_tol(int nj) const {
  using namespace finufft::common;
  const std::size_t avail  = gpu.available_device_memory() + device_bytes_held();
  const std::size_t budget = static_cast<std::size_t>(avail * MAX_MEMORY_FILL);
  const bool show_debug    = opts.debug > 1;
  double first = std::numeric_limits<double>::infinity(); // the first sigma meeting tol
  // the least memory one needs; the largest size_t until a sigma gets a byte count
  std::size_t least = std::numeric_limits<std::size_t>::max();

  for (int ns = MIN_NSPREAD; ns <= MAX_NSPREAD<T>; ++ns) {
    const auto sigma = auto_sigma_for_ns(type, ns);
    // continue because sigma is not really monotone in ns
    if (!sigma) {
      if (show_debug)
        printf("[%s] ns=%2d: (no sigma in range meets tol)\n", __func__, ns);
      continue;
    }
    if (show_debug) printf("[%s] ns=%2d: sig=%.3g:\t", __func__, ns, *sigma);
    if (!std::isfinite(first)) first = *sigma;
    const auto need = estimate_plan_device_bytes(*sigma, nj, budget);
    if (!need) { // the library would refuse it
      if (show_debug) printf("(grid past MAX_NF, or inner t2 cannot meet tol)\n");
      continue;
    }
    if (show_debug)
      printf("bytes_ns=%.3g (budget %.3g)\n", static_cast<double>(*need),
             static_cast<double>(budget));
    if (*need <= budget) return *sigma;
    least = std::min(least, *need);
  }
  // no sigma meets tol: the widest, for check_sigma to report
  if (least == std::numeric_limits<std::size_t>::max())
    return std::isfinite(first) ? first : MAX_AUTO_UPSAMPFAC;
  fprintf(stderr,
          "[%s] error: plan needs at least %zu bytes of device memory to meet tol=%.3g; "
          "%zu bytes available, budget %zu bytes.\n",
          __func__, least, tol, avail, budget);
  throw finufft::exception(FINUFFT_ERR_ALLOC);
}
template double cufinufft_plan_t<float>::best_sigma_for_tol(int) const;
template double cufinufft_plan_t<double>::best_sigma_for_tol(int) const;

// Auto type 3: the upsampfac its inner type 2 is locked to, the smallest candidate of any
// width, for the smallest inner grid. MAX_AUTO_UPSAMPFAC if none meets tol, for the inner
// check_sigma to report.
template<typename T> double cufinufft_plan_t<T>::inner_upsampfac() const {
  using namespace finufft::common;
  std::optional<double> lowest;
  for (int ns = MIN_NSPREAD; ns <= MAX_NSPREAD<T>; ++ns) {
    const auto sigma = auto_sigma_for_ns(2, ns);
    if (sigma && (!lowest || *sigma < *lowest)) lowest = sigma;
  }
  return lowest.value_or(MAX_AUTO_UPSAMPFAC);
}
template double cufinufft_plan_t<float>::inner_upsampfac() const;
template double cufinufft_plan_t<double>::inner_upsampfac() const;
