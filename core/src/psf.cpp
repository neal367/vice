// H11: PSF-aware reconstruction, promoted from .scratch/probe/psf_experiment.cpp.
// Opt-in only: the default path keeps the exact box-sum guarantee; this path
// deliberately waives it and reports a separate residual.
#include "psf.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

#include "forward.h"
#include "kernels.h"
#include "regularization.h"

namespace vice {
namespace {

// Per-thread, like the main residual slot: the engine's contract is one render
// per thread, and a plain global made concurrent PSF renders a data race.
thread_local double g_psf_residual = -1.0;

// Largest declared lens softness accepted, in LR pixels. The gate uses 0.45;
// anything past a few pixels is not lens blur. The cap also bounds the blur
// kernel radius (ceil(3*sigma)), which is linear in memory and time: without it
// a single call with a huge sigma allocates a multi-megabyte kernel and loops
// for minutes — a public ABI must not let one caller wedge a worker.
constexpr double kMaxSigmaLr = 4.0;
// Iteration cap for explicit callers; product default is 16. With the shipped
// eta2=0.10 on Kodak 2x, 24 passes adds +0.039 dB oracle gain at ~1.4x cost
// (check-psf ITERS=24), so 16 stays the default; cost is guarded locally by
// tools/eval/check-perf.mjs.
constexpr int kMaxIters = 256;

// Same overflow rule as the api.cpp entries: scaled dimensions and their
// products must fit int, because the indexing arithmetic is int.
bool dims_fit_int(int w, int h, int scale) {
  if (w <= 0 || h <= 0 || scale <= 0) return false;
  if (w > INT_MAX / scale || h > INT_MAX / scale) return false;
  const long long lw = w, lh = h, s = scale;
  return lw * lh <= INT_MAX && lw * lh * s * s <= INT_MAX;
}

// Reusable separable Gaussian plan: kernel and horizontal scratch are built once
// per reconstruct call instead of per iteration (PSF runs 16 passes).
struct BlurPlan {
  int r = -1;
  std::vector<double> k;
  std::vector<double> tmp;
};

BlurPlan make_blur_plan(double sigma) {
  BlurPlan p;
  if (sigma <= 1e-6) return p;
  p.r = static_cast<int>(std::ceil(sigma * 3.0));
  const size_t n = static_cast<size_t>(2 * p.r + 1);
  p.k.resize(n);
  double sum = 0.0;
  for (int i = -p.r; i <= p.r; i++) {
    p.k[static_cast<size_t>(i + p.r)] = std::exp(-static_cast<double>(i * i) / (2 * sigma * sigma));
    sum += p.k[static_cast<size_t>(i + p.r)];
  }
  for (double& v : p.k) v /= sum;
  return p;
}

// Separable Gaussian. Keeps the original t=-r..r accumulation order per output
// (bit-identical), while processing output columns in f64x2 pairs and keeping
// each tap's loads contiguous. The old loop did a clamped scalar tap loop per
// output pixel; the PSF path re-runs this 2*iters times per channel.
void blur_hr(BlurPlan& p, const std::vector<double>& in, int w, int h,
             std::vector<double>& out) {
  if (p.r < 0) { out = in; return; }
  const int r = p.r;
  const int taps = 2 * r + 1;
  const size_t n = in.size();
  if (p.tmp.size() != n) p.tmp.resize(n);

  // Horizontal pass: tmp = in * k, clamped edges.
  const int safeLo = std::min(w, r);
  const int safeHi = std::max(safeLo, w - r);
  for (int y = 0; y < h; y++) {
    const double* src = in.data() + static_cast<size_t>(y) * w;
    double* dst = p.tmp.data() + static_cast<size_t>(y) * w;
    for (int x = 0; x < safeLo; x++) {
      double acc = 0.0;
      for (int ti = 0; ti < taps; ti++)
        acc += src[std::min(w - 1, std::max(0, x + ti - r))] * p.k[static_cast<size_t>(ti)];
      dst[x] = acc;
    }
    int x = safeLo;
#if defined(__wasm_simd128__)
    for (; x + 2 <= safeHi; x += 2) {
      v128_t acc = wasm_f64x2_splat(0.0);
      for (int ti = 0; ti < taps; ti++) {
        const int t = ti - r;
        acc = wasm_f64x2_add(acc, wasm_f64x2_mul(wasm_v128_load(src + x + t),
                                                 wasm_f64x2_splat(p.k[static_cast<size_t>(ti)])));
      }
      wasm_v128_store(dst + x, acc);
    }
#endif
    for (; x < safeHi; x++) {
      double acc = 0.0;
      for (int ti = 0; ti < taps; ti++)
        acc += src[std::min(w - 1, std::max(0, x + ti - r))] * p.k[static_cast<size_t>(ti)];
      dst[x] = acc;
    }
    for (int xx = safeHi; xx < w; xx++) {
      double acc = 0.0;
      for (int ti = 0; ti < taps; ti++)
        acc += src[std::min(w - 1, std::max(0, xx + ti - r))] * p.k[static_cast<size_t>(ti)];
      dst[xx] = acc;
    }
  }

  // Vertical pass: out = tmp * k, clamped edges.
  out.resize(n);
  std::vector<int> rowOff(static_cast<size_t>(taps));
  for (int y = 0; y < h; y++) {
    for (int ti = 0; ti < taps; ti++)
      rowOff[static_cast<size_t>(ti)] =
          std::min(h - 1, std::max(0, y + ti - r)) * w;
    double* row = out.data() + static_cast<size_t>(y) * w;
    int x = 0;
#if defined(__wasm_simd128__)
    for (; x + 2 <= w; x += 2) {
      v128_t acc = wasm_f64x2_splat(0.0);
      for (int ti = 0; ti < taps; ti++) {
        acc = wasm_f64x2_add(acc,
            wasm_f64x2_mul(wasm_v128_load(p.tmp.data() + rowOff[static_cast<size_t>(ti)] + x),
                           wasm_f64x2_splat(p.k[static_cast<size_t>(ti)])));
      }
      wasm_v128_store(row + x, acc);
    }
#endif
    for (; x < w; x++) {
      double acc = 0.0;
      for (int ti = 0; ti < taps; ti++)
        acc += p.tmp[static_cast<size_t>(rowOff[static_cast<size_t>(ti)]) + x] *
               p.k[static_cast<size_t>(ti)];
      row[x] = acc;
    }
  }
}

// Adjoint of the forward Gaussian blur + box decimation. The residual lives on
// the LR grid, so its Gaussian is applied at LR pixel spacing (sigma_lr), then
// upsampled. Applying the HR sigma here (the old path) over-smoothed by the
// scale factor: sigma 0.45 LR became 0.90 LR -> 1.8 HR at 2x, making declared
// sigma sensitivity asymmetric (over-declaration lost quality).
double reconstruct_psf_channel(const std::vector<double>& lr, int lw, int lh, int s, int iters,
                               double sigma_lr, double sigma_hr, double eta2, std::vector<double>& x,
                               const std::vector<double>* x0) {
  const int hw = lw * s, hh = lh * s;
  const size_t hr_size = static_cast<size_t>(hw) * hh;
  double lo = 1e300, hi = -1e300;
  for (double v : lr) { lo = std::min(lo, v); hi = std::max(hi, v); }

  x = (x0 && x0->size() == hr_size) ? *x0 : upsample(lr, lw, lh, s, kInitKernel);
  RegMaps maps = regularization_maps(lr, lw, lh, s, /*need_freq=*/false);
  UpsamplePlan bilinear = make_upsample_plan(lw, lh, s, kBpKernel);
  RegScratch scratch;

  std::vector<double> blurred, down, rlr, rblur(static_cast<size_t>(lw) * lh), corr, corrected, reg;
  BlurPlan hr_blur = make_blur_plan(sigma_hr);
  BlurPlan lr_blur = make_blur_plan(sigma_lr);
  double res = 0.0;
  for (int t = 0; t < iters; t++) {
    blur_hr(hr_blur, x, hw, hh, blurred);
    box_downsample_into(blurred, hw, hh, s, down);
    double se = 0.0;
    for (size_t i = 0; i < down.size(); i++) {
      const double d = down[i] - lr[i];
      se += d * d;
    }
    res = std::sqrt(se / down.size());
    rlr.resize(down.size());
    for (size_t i = 0; i < down.size(); i++) rlr[i] = lr[i] - down[i];
    // LR-scale adjoint: blur at the LR pixel spacing before upsampling.
    blur_hr(lr_blur, rlr, lw, lh, rblur);
    upsample_apply(bilinear, rblur, corr, blurred);
    corrected.resize(hr_size);
    for (size_t i = 0; i < hr_size; i++) corrected[i] = x[i] + corr[i];
    regularization_step(corrected, hw, hh, maps, 0.0, eta2, reg, scratch);
    for (size_t i = 0; i < hr_size; i++) {
      double v = corrected[i] - reg[i];
      corrected[i] = v < lo ? lo : v > hi ? hi : v;
    }
    x.swap(corrected);
  }
  return res;
}

}  // namespace

int upscale_psf(const unsigned char* in, int w, int h, int ch, int scale,
                unsigned char* out, double sigma_lr, int iters, double eta2) {
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3 && scale != 4 && scale != 8) ||
      !std::isfinite(sigma_lr) || sigma_lr < 0.0 || sigma_lr > kMaxSigmaLr || iters < 0 ||
      iters > kMaxIters || !std::isfinite(eta2) || eta2 < 0.0)
    return -1;
  const int ow = w * scale;
  std::vector<double> lr(static_cast<size_t>(w) * h), x;
  double worst = 0.0;
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[static_cast<size_t>(i)] = in[static_cast<size_t>(i) * ch + c];
    // 8x deconvolves through the 2->4 stages, then applies one bicubic 2x
    // interpolation. Running 16 PSF passes at 8x directly over-smoothed the
    // over-declared-sigma side; the 4x fit + 2x interpolation keeps both
    // sigma sides positive and is much cheaper.
    const int fit_scale = scale == 8 ? 4 : scale;
    if (fit_scale == 4) {
      std::vector<double> prior;
      int stage_scale = 2;
      while (true) {
        const std::vector<double>* init = nullptr;
        std::vector<double> up_init;
        if (!prior.empty()) {
          up_init = upsample(prior, w * (stage_scale / 2), h * (stage_scale / 2), 2, kInitKernel);
          init = &up_init;
        }
        const double r = reconstruct_psf_channel(lr, w, h, stage_scale, iters, sigma_lr,
                                                 sigma_lr * stage_scale, eta2, x, init);
        worst = std::max(worst, r);
        if (stage_scale == fit_scale) break;
        prior = x;
        stage_scale *= 2;
      }
    } else {
      worst = reconstruct_psf_channel(lr, w, h, fit_scale, iters, sigma_lr,
                                      sigma_lr * fit_scale, eta2, x, nullptr);
    }
    if (scale == 8) x = upsample(x, w * 4, h * 4, 2, Kernel::Bicubic);
    for (int by = 0; by < h; by++)
      for (int bx = 0; bx < w; bx++)
        for (int dy = 0; dy < scale; dy++)
          for (int dx = 0; dx < scale; dx++) {
            const double v = x[static_cast<size_t>((by * scale + dy) * ow + bx * scale + dx)];
            const int q = static_cast<int>(std::floor(v + 0.5));
            out[static_cast<size_t>(((by * scale + dy) * ow + bx * scale + dx) * ch + c)] =
                static_cast<unsigned char>(q < 0 ? 0 : q > 255 ? 255 : q);
          }
  }
  g_psf_residual = worst;
  return 0;
}

double psf_last_residual(void) { return g_psf_residual; }

}  // namespace vice

extern "C" int vice_upscale_psf(const unsigned char* in, int w, int h, int ch, int scale,
                                unsigned char* out, double sigma_lr, int iters, double eta2) {
  return vice::upscale_psf(in, w, h, ch, scale, out, sigma_lr, iters, eta2);
}

extern "C" double vice_psf_last_residual(void) { return vice::psf_last_residual(); }
