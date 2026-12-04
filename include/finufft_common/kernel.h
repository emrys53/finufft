#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <type_traits>
#include <vector>

#include <finufft_common/constants.h>
#include <finufft_common/pswf.h>
#include <finufft_common/spread_opts.h>
#include <finufft_common/utils.h>
#include <finufft_errors.h>

namespace finufft::kernel {

template<class F> std::vector<double> poly_fit(F &&f, int n) {
  /* Expects f, a function handle for arguments on [-1,1]. Returns vector of n
     coefficients a_{n-1}, ... a_1, a_0 of degree-(n-1) polynomial that
     interpolates f at a set of hard-wired Chebyshev nodes. The fit is always
     double; the caller rounds the result to its own storage precision.

     Barbone, Fall 2025.
     Barnett 12/29/25-1/13/26 removed a,b to simplify; no poly defn confusion.
  */

  // 1) Type-1 Chebyshev nodes t_k, data samples y_k = f(t_k)
  std::vector<double> t(n), y(n);
  for (int k = 0; k < n; ++k) {
    t[k] = std::cos(((2 * k + 1) * common::PI) / (2.0 * n)); // in (-1,1)
    // t[k]     = std::cos((k * common::PI) / (n - 1)); // type-2 in [-1,1] also ok
    y[k] = f(t[k]); // evaluate this sample
  }

  // 2) Newton divided differences on t: coef[j] = f[t0,..,tj]
  std::vector<double> coef = y;
  for (int j = 1; j < n; ++j)
    for (int i = n - 1; i >= j; --i)
      coef[i] = (coef[i] - coef[i - 1]) / (t[i] - t[i - j]);

  // 3) Convert Newton form to monomial coeffs in t (low→high)
  // Multiply a polynomial p(t) by (t - c).
  // Input p holds coefficients low->high (p[0] + p[1] t + p[2] t^2 + ...).
  // Returns r of length p.size()+1 so that r represents (t - c)*p(t).
  // Concretely: r[i] = -c*p[i] + (i>0 ? p[i-1] : 0) for i=0..p.size()-1,
  // and r[p.size()] = p[p.size()-1].
  auto mul_by_linear = [](const std::vector<double> &p, double c) {
    std::vector<double> r(p.size() + 1, 0.0);
    for (std::size_t i = 0; i < p.size(); ++i) {
      r[i] += -c * p[i]; // (t - c)*p
      r[i + 1] += p[i];
    }
    return r;
  };

  std::vector<double> c(n, 0.0);  // output coefficients in t
  std::vector<double> basis{1.0}; // Π_{m<j} (t - t_m), low→high
  c[0] += coef[0];
  for (int j = 1; j < n; ++j) {
    basis = mul_by_linear(basis, t[j - 1]);
    for (std::size_t m = 0; m < basis.size(); ++m) c[m] += coef[j] * basis[m];
  }
  std::reverse(c.begin(), c.end()); // convert to Horner ordering (high -> low)
  return c;
}

// min and max number of poly coeffs allowed (compiled) for a given spread width ns.
// Since for low upsampfacs, ns=16 can need only nc~12, allow such low nc here.
// Budget rules, not approximation-theory ones: they track the degree the aliasing
// tolerance needs, which stops short of where the fit saturates.
// Note: spreadinterp.cpp compilation time grows with the gap between these bounds...
template<class T> inline constexpr int max_nc_given_ns(int ns) {
  return std::min(common::MAX_NC<T>, ns + 3);
}
template<class T> inline constexpr int min_nc_given_ns(int ns) {
  // must stay in bounds from constants.h, and never above the max
  return std::min(max_nc_given_ns<T>(ns), std::max(common::MIN_NC, ns - 4));
}

// The spread/interp kernel phi_beta(z) on z in [-1,1]. Not performance-critical;
// used only for polynomial interpolation (precompute_horner_coeffs). Always double.
// Defined in src/common/kernel.cpp.
std::function<double(double)> kernel_definition_lambda(const finufft_spread_opts &spopts);

int theoretical_kernel_ns(double tol, int dim, int type, double sigma);

// Evaluate the piecewise-polynomial kernel approximant at one ordinate. x is in grid
// units, support [-ns/2, ns/2]; returns phi(2x/ns) in the 2019 paper's notation.
// coeffs[j*stride + i] is Horner coefficient j (j=0 highest degree) of panel i, the
// layout fit_horner_coeffs writes and the vector evaluators read. Need not be fast.
template<class T>
inline T evaluate_kernel_horner(T x, int ns, int nc, const T *coeffs,
                                std::size_t stride) {
  const T ns2 = T(ns) / T(2);                          // half width, in grid points
  for (int i = 0; i < ns; ++i) {                       // find the panel x falls in
    if (x > -ns2 + T(i) && x <= -ns2 + T(i) + T(1)) {
      const T z = std::fma(T(2), x - T(i), T(ns - 1)); // panel maps to z in [-1,1]
      T res     = T(0);
      for (int j = 0; j < nc; ++j) // Horner loop, highest degree first
        res = std::fma(res, z, coeffs[j * stride + i]);
      return res;
    }
  }
  return T(0);
}

// Fit the piecewise-Horner approximant of the kernel spopts selects: one
// degree-(nc_fit-1) polynomial per grid-cell panel. Writes nc_fit*stride coefficients
// to out in evaluate_kernel_horner's layout, zeroing columns [nspread, stride).
// Then truncates: a leading row below tol_cutoff on every panel carries no accuracy,
// so the surviving rows shift left and the freed tail is zeroed. Returns nc, the rows
// the evaluators must read, never below min_nc_given_ns<T>(nspread). tol_cutoff <= 0
// disables truncation and pins nc to nc_fit, which the GPU needs for its compile-time
// nc. Shared by the CPU plan (SIMD-padded stride) and the GPU plan (stride == ns).
// Barbone Fall 2025; Barnett & Lu edits and two bugs fixed Jan 2026; to common 8/26.
template<class T>
int fit_horner_coeffs(const finufft_spread_opts &spopts, int nc_fit, std::size_t stride,
                      double tol_cutoff, T *out) {
  const int ns             = spopts.nspread;
  const auto kernel_lambda = kernel_definition_lambda(spopts);
  std::fill(out, out + std::size_t(nc_fit) * stride, T(0));

  int nc_needed = common::MIN_NC;           // max over panels of the degrees that matter
  for (int i = 0; i < ns; ++i) {            // ............ loop over panels
    const double xshift = 2.0 * i + 1 - ns; // center of panel i, in [-ns,ns]
    // affine map of x in [-1,1] onto panel i, then the kernel there.
    // The fit is always double; T sets the storage precision only.
    const auto coeffs =
        poly_fit([&](double x) { return kernel_lambda((x + xshift) / ns); }, nc_fit);
    for (int j = 0; j < nc_fit; ++j) out[j * stride + i] = T(coeffs[j]);
    if (tol_cutoff <= 0) continue;
    // highest degree whose coefficient still matters on this panel. Experiments
    // showed a cutoff of 0.1*tol still left an error bump at ns=15.
    for (int j = 0; j < nc_fit; ++j)
      if (std::abs(coeffs[j]) >= tol_cutoff) {
        nc_needed = std::max(nc_needed, nc_fit - j);
        break;
      }
  } // ...................................................
  if (tol_cutoff <= 0) return nc_fit;

  // keep nc inside the compiled range, then shift left so row nc-1 holds the const term
  const int nc = std::max(nc_needed, min_nc_given_ns<T>(ns));
  if (nc < nc_fit) {
    const int shift = nc_fit - nc;
    for (int j = 0; j < nc; ++j)
      std::copy_n(out + std::size_t(j + shift) * stride, stride,
                  out + std::size_t(j) * stride);
    std::fill(out + std::size_t(nc) * stride, out + std::size_t(nc_fit) * stride, T(0));
  }
  return nc;
}

double min_sigma_for_aliasing_error(double tol, int dim, int type, int ns);

double min_sigma_for_deconv_error(double tol, int dim, int ns, double eps_mach);

// The smallest upsampfac at which width ns meets tol: the larger bound above, or +inf.
double min_sigma_for_tol(double tol, int dim, int type, int ns, double eps_mach);

// check_sigma's test: tol at or above rounding_error of the mode diagonal, and sigma at
// or above min_sigma_for_tol for width ns.
bool sigma_meets_tol(double tol, int dim, int type, int ns, double sigma,
                     double mode_diagonal, double eps_mach);

// Clamp a theoretical kernel width to the width the plan will actually use: clip to
// [MIN_NSPREAD, MAX_NSPREAD] (widest spreadinterp template compiled),
// then the float catastrophic-cancellation guard. Shared by setup_spreadinterp() and
// the upsampfac heuristic so they agree on the width.
int clamp_kernel_ns(int ns, double upsampfac, int dim, bool is_float);

// The width a plan uses at upsampfac: clamp_kernel_ns of theoretical_kernel_ns.
int kernel_ns_at_sigma(double tol, int dim, int type, double upsampfac, bool is_float);

void set_kernel_shape_given_ns(finufft_spread_opts &opts, int debug);

// Analytic PSWF self-FT parameters. The order-0 PSWF is an eigenfunction of the
// finite Fourier transform, so the kernel's continuous FT is a rescaled copy of the
// kernel itself: phihat(xi) = prefac * phi(grid_scale*xi), with phi the Horner
// approximant (evaluate_kernel_runtime, grid-unit arg), grid_scale = J2^2/beta,
// J2 = nspread/2, and prefac = phihat(0) = int phi dx (as phi(0)=1). That integral
// is closed-form from the panel coeffs: on panel i, phi = sum_j coeffs[j*stride+i]
// z^(nc-1-j), z in [-1,1], dz = 2dx, so odd powers cancel and the whole setup is
// ~ns.nc/2 flops, no quadrature. Integrating the approximant rather than the exact
// PSWF makes phihat the FT of the function actually spread. Valid only inside the
// kernel support, |xi| <= 1/grid_scale = 2.beta/nspread; type-3 deconv evaluates at
// |xi| <= pi/upsampfac (= h.gam.S, setpts), and over every reachable (tol, dim,
// precision, upsampfac >= 1.1) the margin 2.beta/nspread - pi/upsampfac is >= 0.47
// for kerformula 7-9. Returns (grid_scale, prefac). Used by the type-3 per-target
// evaluator (Kernel_onedim_FT); type-1/2 fseries keeps quadrature. GPU-reusable.
// Barbone 7/23/26.
template<class TF>
inline std::tuple<double, double> pswf_selfft_params(
    int nspread, double beta, const TF *coeffs, int nc, int stride) {
  double prefac = 0;
  for (int i = 0; i < nspread; ++i)
    for (int j = nc - 1; j >= 0; j -= 2) // even powers of z only
      prefac += double(coeffs[j * stride + i]) / (nc - j);
  const double J2 = nspread / 2.0; // half-width of kernel z-support
  return {J2 * J2 / beta, prefac};
}

template<class T, int NS, int NC> inline constexpr bool ValidKernelParams() noexcept {
  // NS = nspread (kernel width), NC = # poly coeffs in Horner evaluator.
  // Defines the compiled range of NC for each NS, in spreadinterp.
  // Other instantiations can be
  // compiled away at call sites using if constexpr to reduce binary size.
  // Barbone Dec 2025.
  // AHB changed to use the above two expressions, but needs checking if compile-time ok
  return (NC >= min_nc_given_ns<T>(NS)) && (NC <= max_nc_given_ns<T>(NS));
}

} // namespace finufft::kernel

namespace finufft::common {

// These are documented at their source code in kernel.cpp:

BIGINT fine_grid_len(double sigma, double n_modes, int ns);
std::tuple<BIGINT, double, double> nhg_type3(double sigma, double X, double S, int ns,
                                             BIGINT max_nf);
double rounding_error(double eps_mach, double mode_diagonal);

template<typename Array> double mode_diagonal(int dim, const Array &n) {
  double sum = 0.0;
  for (int idim = 0; idim < dim; ++idim) sum += static_cast<double>(n[idim]) * n[idim];
  return std::sqrt(sum);
}

} // namespace finufft::common
