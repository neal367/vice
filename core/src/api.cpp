#include "vice.h"
#include <climits>
#include <cmath>
#include <vector>
#include "burst.h"
#include "color.h"
#include "ibp.h"
#include "kernels.h"
#include "noisy.h"
#include "progressive.h"
#include "psf.h"

namespace {
// Per-thread: the engine keeps no other mutable state, so making the residual
// slot thread-local makes concurrent renders on separate threads independent
// (the previous plain global was the documented thread-unsafety).
thread_local double g_last_residual = -1.0;

// Product deblock policy (H10): OFF by default.
// Measured 2026-11 on the 24-image Kodak corpus (tools/eval/bench-photos.mjs):
// with the correction disabled, mean PSNR rises +0.01 dB at 2x and +0.02 dB at
// 4x on clean inputs — and +0.01 dB on JPEG-blocky LR inputs (ffmpeg q:v 8),
// the case it exists for. The +-0.25-level cap is too small to pull a real
// block boundary back, while the ratio gate fires on natural 8-grid content,
// so every pass it takes is currently a small loss. The machinery stays wired
// for experiments: eta3 > 0 re-enables it unchanged.
constexpr double kDeblockEta3 = 0.0;

// Clamp to a sample domain expressed as its maximum. Both depths route through
// this so a quantiser never carries its own copy of the bounds.
template <int MAXV>
double clamp_sample(double v) {
  return v < 0.0 ? 0.0 : v > static_cast<double>(MAXV) ? static_cast<double>(MAXV) : v;
}

// Ranged-entry contract guard: both endpoints finite and ordered. NaN/inf or
// an inverted range would otherwise poison clamp+project silently.
bool valid_range(double lo, double hi) {
  return std::isfinite(lo) && std::isfinite(hi) && lo <= hi;
}

// Output dimensions are computed in int (ow = w * scale, and the per-pixel
// loops index with int products). A width/height that overflows that range is
// a caller bug that would otherwise be signed-overflow UB before any allocation
// could fail, so it is rejected at the boundary.
//
// scale is checked before dividing: entries call this before their scale-set
// check, and INT_MAX / 0 is integer division by zero.
bool dims_fit_int(int w, int h, int scale) {
  if (w <= 0 || h <= 0 || scale <= 0) return false;
  if (w > INT_MAX / scale || h > INT_MAX / scale) return false;
  // The per-pixel loops index with int products of the full geometry, so the
  // source area and the scaled area must both fit as well (a cast to size_t
  // outside the expression does not make the expression itself safe).
  const long long lw = w, lh = h, s = scale;
  return lw * lh <= INT_MAX && lw * lh * s * s <= INT_MAX;
}

// Noise-level guard. Sign alone is not enough: NaN fails every comparison in
// the soft threshold (data term collapses to zero) and +inf zeroes every
// residual (the loop returns its lanczos init untouched). Both would come back
// with rc=0 and look like a successful reconstruction.
bool valid_eps(double eps) { return std::isfinite(eps) && eps >= 0.0; }

// Integer-exact block quantization: round, then push ±1 along the largest
// fractional headroom until the block sums to s²× the source sample exactly.
// Always terminates exact: target ∈ [0, MAXV·s²], and err ≠ 0 implies some
// pixel has headroom in the needed direction. Kills ringing residue as a side
// effect (overshoot pixels are the first donors/recipients).
//
// One template serves both sample depths; the only differences are the clamp
// range and the output type, and the greedy rule is provably identical for
// both, so keeping two copies only risked them drifting apart.
template <typename Sample, int MAXV>
void quantize_exact(const double* blk, int s, double target, Sample* out) {
  const int n = s * s;
  int stack_vals[64];
  double stack_frac[64];
  std::vector<int> heap_vals;
  std::vector<double> heap_frac;
  int* vals = stack_vals;
  double* frac = stack_frac;
  if (n > 64) {
    heap_vals.resize(n);
    heap_frac.resize(n);
    vals = heap_vals.data();
    frac = heap_frac.data();
  }
#ifdef VICE_EXPERIMENT_QUANTIZER
  // E4: prefer the flattest in-block samples when spending the ±1 correction,
  // so an edge sample is less likely to be the one that changes. Sums stay exact.
  // Verdict 2026-12 (24 Kodak, 2x/4x): REJECTED. PSNR -0.057 dB, SSIM -0.0012,
  // ringing +0.034 levels/px vs the fractional-only greedy rule below; the
  // E4 hook stays for experiments, product stays on largest-fractional donor.
  double stack_clamped[64];
  std::vector<double> heap_clamped;
  double* clamped = stack_clamped;
  if (n > 64) {
    heap_clamped.resize(n);
    clamped = heap_clamped.data();
  }
#endif
  long sum = 0;
  for (int i = 0; i < n; i++) {
    double c = clamp_sample<MAXV>(blk[i]);
    // Defensive: a non-finite estimate must never reach the float->int cast
    // below (that conversion is UB). Upstream now guarantees finite planes,
    // but this is the last gate before the cast.
    if (!std::isfinite(c)) c = 0.0;
    int q = static_cast<int>(std::floor(c + 0.5));
    if (q < 0) q = 0;
    if (q > MAXV) q = MAXV;
    vals[i] = q;
    frac[i] = c - q;  // ∈ [-0.5, 0.5]: >0 wants up, <0 wants down
#ifdef VICE_EXPERIMENT_QUANTIZER
    clamped[i] = c;
#endif
    sum += q;
  }
  long err = std::lround(target) - sum;
#ifdef VICE_EXPERIMENT_QUANTIZER
  const auto local_grad = [&](int i) {
    const int x = i % s, y = i / s;
    const int xm = x > 0 ? x - 1 : x, xp = x + 1 < s ? x + 1 : x;
    const int ym = y > 0 ? y - 1 : y, yp = y + 1 < s ? y + 1 : y;
    return std::fabs(clamped[y * s + xp] - clamped[y * s + xm]) +
           std::fabs(clamped[yp * s + x] - clamped[ym * s + x]);
  };
#endif
  while (err != 0) {
    int best = -1;
    if (err > 0) {
      double bf = -1e9;
#ifdef VICE_EXPERIMENT_QUANTIZER
      double bg = 1e18;
      for (int i = 0; i < n; i++) {
        if (vals[i] >= MAXV) continue;
        const double g = local_grad(i);
        if (g < bg - 1e-9 || (std::fabs(g - bg) <= 1e-9 && frac[i] > bf)) {
          bf = frac[i]; bg = g; best = i;
        }
      }
#else
      for (int i = 0; i < n; i++)
        if (vals[i] < MAXV && frac[i] > bf) { bf = frac[i]; best = i; }
#endif
      if (best < 0) break;
      vals[best]++;
      frac[best] -= 1.0;
      err--;
    } else {
      double bf = 1e9;
#ifdef VICE_EXPERIMENT_QUANTIZER
      double bg = 1e18;
      for (int i = 0; i < n; i++) {
        if (vals[i] <= 0) continue;
        const double g = local_grad(i);
        if (g < bg - 1e-9 || (std::fabs(g - bg) <= 1e-9 && frac[i] < bf)) {
          bf = frac[i]; bg = g; best = i;
        }
      }
#else
      for (int i = 0; i < n; i++)
        if (vals[i] > 0 && frac[i] < bf) { bf = frac[i]; best = i; }
#endif
      if (best < 0) break;
      vals[best]--;
      frac[best] += 1.0;
      err++;
    }
  }
  for (int i = 0; i < n; i++) out[i] = static_cast<Sample>(vals[i]);
}

// One channel's block quantisation: read the fitted HR plane through `pixel`
// (identity for level-unit paths, ×257 for the 16-bit gather, sRGB transfer for
// the linear driver), pin every block to `target(by,bx)`, scatter interleaved.
// Every product path used to carry its own copy of this loop.
template <typename Sample, int MAXV, typename PixelFn, typename TargetFn>
void quantize_channel_blocks(const std::vector<double>& x, int w, int h, int scale, int ow,
                             int ch, int c, PixelFn pixel, TargetFn target, Sample* out) {
  const int s2 = scale * scale;
  std::vector<double> blk(static_cast<size_t>(s2));
  std::vector<Sample> qblk(static_cast<size_t>(s2));
  for (int by = 0; by < h; by++)
    for (int bx = 0; bx < w; bx++) {
      for (int dy = 0; dy < scale; dy++)
        for (int dx = 0; dx < scale; dx++)
          blk[(size_t)dy * scale + dx] =
              pixel(x[(size_t)(by * scale + dy) * ow + bx * scale + dx]);
      quantize_exact<Sample, MAXV>(blk.data(), scale, target(by, bx), qblk.data());
      for (int dy = 0; dy < scale; dy++)
        for (int dx = 0; dx < scale; dx++)
          out[(size_t)((by * scale + dy) * ow + bx * scale + dx) * ch + c] =
              qblk[(size_t)dy * scale + dx];
    }
}

// 4x/8x post-pass (8- and 16-bit paths): the null-space detail inside each
// block has a scalar calibration but its orientation/ringing is still
// error-prone. A short two-pass average along the LR structure-tensor tangent,
// weighted by coherence, removes across-edge ringing while preserving
// along-edge detail. It runs on the exact integer output and re-pins block
// sums through the same quantiser, so the exact-sum contract holds. Support is
// local (LR 3x3 plus a few HR pixels), so tiled and whole-image runs stay
// bit-exact. Measured on Kodak + held-out Set5/Set14 4x/8x (see
// tools/eval/README.md).
template <typename Sample, int MAXV>
void tangent_smooth_channel(const std::vector<double>& lr, int w, int h,
                            Sample* out, int ow, int ch, int c, int scale) {
  const int s = scale;
  constexpr double kTangentLr = 0.375;
  constexpr double kTangentCohPow = 1.5;
  constexpr int kTangentPasses = 2;
  const int hw = w * s, hh = h * s;
  const size_t n = static_cast<size_t>(hw) * hh;
  std::vector<Sample> plane(n), next(n);
  for (int y = 0; y < hh; y++)
    for (int x = 0; x < hw; x++)
      plane[static_cast<size_t>(y) * hw + x] =
          out[(static_cast<size_t>(y) * ow + x) * ch + c];

  auto at = [&](int xx, int yy) {
    xx = xx < 0 ? 0 : xx >= w ? w - 1 : xx;
    yy = yy < 0 ? 0 : yy >= h ? h - 1 : yy;
    return lr[static_cast<size_t>(yy) * w + xx];
  };
  const size_t n_lr = static_cast<size_t>(w) * h;
  std::vector<double> tx(n_lr), ty(n_lr), coh(n_lr), target(n_lr);
  // The initial exact quantiser already pinned each block's mean to the
  // source sample; recover it directly so both sample depths share the pass.
  for (int by = 0; by < h; by++) {
    for (int bx = 0; bx < w; bx++) {
      double sum = 0.0;
      for (int dy = 0; dy < s; dy++)
        for (int dx = 0; dx < s; dx++)
          sum += static_cast<double>(plane[static_cast<size_t>(by * s + dy) * hw + bx * s + dx]);
      target[static_cast<size_t>(by) * w + bx] = sum / (s * s);
    }
  }
  for (int by = 0; by < h; by++) {
    for (int bx = 0; bx < w; bx++) {
      double sxx = 0.0, sxy = 0.0, syy = 0.0;
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          const int xx = bx + dx, yy = by + dy;
          const double gx = (at(xx + 1, yy) - at(xx - 1, yy)) * 0.5;
          const double gy = (at(xx, yy + 1) - at(xx, yy - 1)) * 0.5;
          sxx += gx * gx;
          sxy += gx * gy;
          syy += gy * gy;
        }
      }
      const double tr = sxx + syy;
      const double det = sxx * syy - sxy * sxy;
      const double disc = std::sqrt(std::max(0.0, tr * tr - 4.0 * det));
      const double cc = tr > 1e-12 ? disc / tr : 0.0;
      const double th = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
      const size_t i = static_cast<size_t>(by) * w + bx;
      tx[i] = -std::sin(th);
      ty[i] = std::cos(th);
      coh[i] = cc;
    }
  }
  const double off = kTangentLr * s;
  auto clamp_i = [](int i, int nn) { return i < 0 ? 0 : i >= nn ? nn - 1 : i; };
  auto sample = [&](const std::vector<Sample>& p, double fx, double fy) {
    const int ix = static_cast<int>(std::floor(fx));
    const double ax = fx - ix;
    const int iy = static_cast<int>(std::floor(fy));
    const double ay = fy - iy;
    const int x0 = clamp_i(ix, hw), x1 = clamp_i(ix + 1, hw);
    const int y0 = clamp_i(iy, hh), y1 = clamp_i(iy + 1, hh);
    const double a = static_cast<double>(p[static_cast<size_t>(y0) * hw + x0]);
    const double b = static_cast<double>(p[static_cast<size_t>(y0) * hw + x1]);
    const double cc = static_cast<double>(p[static_cast<size_t>(y1) * hw + x0]);
    const double d = static_cast<double>(p[static_cast<size_t>(y1) * hw + x1]);
    return (a * (1.0 - ax) + b * ax) * (1.0 - ay) + (cc * (1.0 - ax) + d * ax) * ay;
  };
  for (int pass = 0; pass < kTangentPasses; pass++) {
    for (int by = 0; by < h; by++) {
      for (int bx = 0; bx < w; bx++) {
        const size_t bi = static_cast<size_t>(by) * w + bx;
        const double alpha = coh[bi] > 0.0 ? std::pow(coh[bi], kTangentCohPow) : 0.0;
        double vals[64];
        for (int dy = 0; dy < s; dy++) {
          const int y = by * s + dy;
          for (int dx = 0; dx < s; dx++) {
            const int xp = bx * s + dx;
            const double v = static_cast<double>(plane[static_cast<size_t>(y) * hw + xp]);
            double outv = v;
            if (alpha > 0.0) {
              const double a = sample(plane, xp - off * tx[bi], y - off * ty[bi]);
              const double b = sample(plane, xp + off * tx[bi], y + off * ty[bi]);
              outv = v + alpha * (0.5 * (a + b) - v);
            }
            vals[dy * s + dx] = outv;
          }
        }
        // Restore the block mean before the ±1 quantizer: the tangent samples
        // can cross into a neighbouring LR block, and a large mean drift would
        // make the exact sum correction O(drift) per block (measured minutes on
        // a noise pattern) instead of O(round-off).
        double mean = 0.0;
        for (int k = 0; k < s * s; k++) mean += vals[k];
        mean = mean / (s * s) - target[bi];
        for (int k = 0; k < s * s; k++) vals[k] -= mean;
        Sample qblk[64];
        quantize_exact<Sample, MAXV>(vals, s, static_cast<double>(s * s) * target[bi], qblk);
        for (int dy = 0; dy < s; dy++)
          for (int dx = 0; dx < s; dx++)
            next[static_cast<size_t>(by * s + dy) * hw + bx * s + dx] = qblk[dy * s + dx];
      }
    }
    plane.swap(next);
  }
  for (int y = 0; y < hh; y++)
    for (int x = 0; x < hw; x++)
      out[(static_cast<size_t>(y) * ow + x) * ch + c] =
          plane[static_cast<size_t>(y) * hw + x];
}
}  // namespace

unsigned vice_abi_version(void) { return VICE_ABI_VERSION; }

namespace {
// One channel of reconstruction, no quantisation: the float64 HR plane in
// 0..255 "level" units, which is what every tuned constant (eta2, descriptor
// thresholds) is calibrated in. Constant channels are reported, not expanded.
// Scales 4 and 8 stage hierarchically (2→4, 2→4→8); 2 and 3 are single-stage.
struct ChannelFit {
  std::vector<double> x;
  double worst = 0.0;   // worst stage residual vs the observation
  bool constant = false;
  double value = 0.0;
};

ChannelFit fit_channel(const std::vector<double>& lr, int w, int h, int scale,
                       const double* clamp_lo_hi, bool preserve_sublevel = false) {
  ChannelFit fit;
  const size_t n_lr = static_cast<size_t>(w) * h;
  const double v0 = lr[0];
  bool is_constant = true;
  for (size_t i = 1; i < n_lr; ++i) {
    if (lr[i] != v0) { is_constant = false; break; }
  }
  if (is_constant) {
    fit.constant = true;
    fit.value = v0;
    return fit;
  }
  const vice::DeblockParams deblock{kDeblockEta3, 0.5};
  if (scale == 4 || scale == 8) {
    auto p = vice::reconstruct_progressive(lr, w, h, scale, VICE_ITERS, clamp_lo_hi, &deblock,
                                           preserve_sublevel);
    for (const auto& st : p.stages) fit.worst = std::max(fit.worst, st.residual_vs_y);
    fit.x = std::move(p.final);
  } else {
    auto r = vice::reconstruct_ibp(lr, w, h, scale, VICE_ITERS, nullptr, clamp_lo_hi, &deblock,
                                   /*apply_detail=*/true, preserve_sublevel);
    fit.worst = r.residuals.back();
    fit.x = std::move(r.x);
  }
  return fit;
}

// One byte channel: fit, then integer-exact quantisation against the source.
// Optional clamp override keeps tiled runs consistent with whole-image runs.
double upscale_channel(const std::vector<double>& lr, int w, int h, int scale,
                       unsigned char* out, int ow, int ch, int c, const double* clamp_lo_hi) {
  // Constant-channel fast path: all pixels identical (alpha=255 in 4-channel
  // images, uniform background tiles) reconstructs to an exact constant field,
  // so block sums are preserved with zero quantisation error.
  ChannelFit fit = fit_channel(lr, w, h, scale, clamp_lo_hi);
  if (fit.constant) {
    const unsigned char b0 =
        static_cast<unsigned char>(std::round(std::max(0.0, std::min(255.0, fit.value))));
    const int oh = h * scale;
    for (int by = 0; by < oh; ++by) {
      const size_t row_offset = static_cast<size_t>(by) * ow * ch + c;
      for (int bx = 0; bx < ow; ++bx) out[row_offset + static_cast<size_t>(bx) * ch] = b0;
    }
    return 0.0;
  }
  const int s2 = scale * scale;
  quantize_channel_blocks<unsigned char, 255>(
      fit.x, w, h, scale, ow, ch, c, [](double v) { return v; },
      [&](int by, int bx) { return static_cast<double>(s2) * lr[(size_t)by * w + bx]; }, out);
  if (scale == 4 || scale == 8)
    tangent_smooth_channel<unsigned char, 255>(lr, w, h, out, ow, ch, c, scale);
  return fit.worst;
}

// 16-bit channel. The reconstruction runs in level units (u16 scaled by
// 255/65535 = 1/257), so every tuned constant keeps its meaning and a u16 image
// whose samples are exactly k*257 reconstructs to exactly k times the 8-bit
// result. The fit is then scaled back to full 16-bit range and quantised with
// block sums pinned to s^2 * source, at 16-bit granularity.
double upscale_channel_u16(const std::vector<double>& lr, const unsigned short* src,
                           int w, int h, int scale, unsigned short* out, int ow, int ch, int c,
                           const double* clamp_lo_hi) {
  ChannelFit fit = fit_channel(lr, w, h, scale, clamp_lo_hi, /*preserve_sublevel=*/true);
  if (fit.constant) {
    const double v = std::round(std::max(0.0, std::min(65535.0, fit.value * 257.0)));
    const unsigned short b0 = (unsigned short)v;
    const int oh = h * scale;
    for (int by = 0; by < oh; ++by) {
      const size_t row_offset = static_cast<size_t>(by) * ow * ch + c;
      for (int bx = 0; bx < ow; ++bx) out[row_offset + static_cast<size_t>(bx) * ch] = b0;
    }
    return 0.0;
  }
  const int s2 = scale * scale;
  quantize_channel_blocks<unsigned short, 65535>(
      fit.x, w, h, scale, ow, ch, c, [](double v) { return v * 257.0; },
      [&](int by, int bx) {
        return static_cast<double>(s2) * static_cast<double>(src[(size_t)(by * w + bx) * ch + c]);
      },
      out);
  if (scale == 4 || scale == 8)
    tangent_smooth_channel<unsigned short, 65535>(lr, w, h, out, ow, ch, c, scale);
  return fit.worst;
}
}  // namespace

int vice_upscale(const unsigned char* in, int w, int h, int ch, int scale, unsigned char* out) {
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3 && scale != 4))
    return -1;
  const int ow = w * scale;
  double worst = 0.0;
  std::vector<double> lr(static_cast<size_t>(w) * h);
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c];
    // Scale 4 uses hierarchical 2→4 staging (Stage-4 adoption: +0.07 dB mean,
    // no reversals); 2/3 stay single-stage. Intermediates are float64;
    // exact-sum quantization applies once at the final scale below.
    worst = std::max(worst, upscale_channel(lr, w, h, scale, out, ow, ch, c, nullptr));
  }
  g_last_residual = worst;
  return 0;
}

// ABI v6: 16-bit path. Samples are 0..65535. The reconstruction runs in the
// engine's native level units (sample / 257, because 65535 = 255 * 257), so
// eta2, the descriptor thresholds and the stage policy all keep their meaning;
// the fit is then scaled back and quantised with every s x s block summing to
// exactly s^2 * source at 16-bit granularity. Scales 2, 3, 4, 8 (4 and 8 staged
// 2->4 and 2->4->8, same as the 8-bit path).
int vice_upscale_u16(const unsigned short* in, int w, int h, int ch, int scale,
                     unsigned short* out) {
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3 && scale != 4 && scale != 8))
    return -1;
  const int ow = w * scale;
  double worst = 0.0;
  std::vector<double> lr(static_cast<size_t>(w) * h);
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c] / 257.0;
    worst = std::max(worst,
                     upscale_channel_u16(lr, in, w, h, scale, out, ow, ch, c, nullptr));
  }
  g_last_residual = worst;
  return 0;
}

// ABI v7: tiled 16-bit. Same per-channel contract as vice_upscale_u16, except
// the clamp range is caller-supplied (global channel range, in 16-bit sample
// units) so tiles stitch bit-exactly against a whole-image run.
int vice_upscale_ranged_u16(const unsigned short* in, int w, int h, int ch, int scale,
                            unsigned short* out, const double* clamp_lo_hi) {
  if (!in || !out || !clamp_lo_hi || !dims_fit_int(w, h, scale) ||
      (ch != 1 && ch != 3 && ch != 4) || (scale != 2 && scale != 3 && scale != 4))
    return -1;
  for (int c = 0; c < ch; c++)
    if (!valid_range(clamp_lo_hi[(size_t)c * 2], clamp_lo_hi[(size_t)c * 2 + 1]) ||
        clamp_lo_hi[(size_t)c * 2] < 0.0 || clamp_lo_hi[(size_t)c * 2 + 1] > 65535.0)
      return -1;
  const int ow = w * scale;
  double worst = 0.0;
  std::vector<double> lr(static_cast<size_t>(w) * h);
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c] / 257.0;
    // The clamp reaches fit_channel in level units, like every other constant.
    const double range[2] = {clamp_lo_hi[(size_t)c * 2] / 257.0,
                             clamp_lo_hi[(size_t)c * 2 + 1] / 257.0};
    worst = std::max(worst,
                     upscale_channel_u16(lr, in, w, h, scale, out, ow, ch, c, range));
  }
  g_last_residual = worst;
  return 0;
}


// ABI v8: noise tolerance (opt-in). See noisy.h — this path deliberately does
// NOT honour the exact block-sum guarantee, because that guarantee is what pins
// sensor noise into the output. eps is the declared noise level in the sample
// units of the buffer (0..255 or 0..65535); it is soft-thresholded out of the
// data term and nothing is projected afterwards.
namespace {
vice::NoisyParams noisy_params(double eps) {
  vice::NoisyParams p;
  p.iters = 8;
  p.eta2 = 0.5;
  p.eps = eps;
  return p;
}

vice::NoisyParams shot_params(double a, double b, double k) {
  vice::NoisyParams p;
  p.iters = 8;
  p.eta2 = 0.5;
  p.a = a;
  p.b = b;
  p.k = k;
  return p;
}

// Write a reconstructed float plane into one interleaved channel. The noisy
// lanes all do exactly this — plain rounding, no block-sum projection, because
// waiving that guarantee is the point of the mode — so the loop lives once.
template <typename Sample, int MAXV>
void write_plane_rounded(const std::vector<double>& x, int ow, int oh, int ch, int c,
                         double gain, Sample* out) {
  for (int y = 0; y < oh; y++) {
    const size_t row = static_cast<size_t>(y) * ow;
    for (int x2 = 0; x2 < ow; x2++) {
      double v = x[row + x2] * gain;
      if (!std::isfinite(v)) v = 0.0;
      const int q = static_cast<int>(std::floor(v + 0.5));
      out[(row + x2) * ch + c] = static_cast<Sample>(q < 0 ? 0 : q > MAXV ? MAXV : q);
    }
  }
}

// Stage policy mirrors the product path: 2 and 3 single-stage, 4 as 2->4,
// 8 as 2->4->8, each stage fitting against the original observation.
double noisy_channel(const std::vector<double>& lr, int w, int h, int scale,
                     std::vector<double>& x, const vice::NoisyParams& p,
                     const double* clamp_lo_hi = nullptr) {
  if (scale == 2 || scale == 3) return vice::reconstruct_noisy(lr, w, h, scale, p, x, clamp_lo_hi);
  double worst = 0.0;
  std::vector<double> prior, init, stage_x;
  for (int stage = 2;; stage *= 2) {
    const std::vector<double>* initp = nullptr;
    if (!prior.empty()) {
      init = vice::upsample(prior, w * (stage / 2), h * (stage / 2), 2, vice::Kernel::Lanczos3);
      initp = &init;
    }
    worst = std::max(worst, vice::reconstruct_noisy(lr, w, h, stage, p, stage_x, clamp_lo_hi, initp));
    if (stage == scale) {
      x = std::move(stage_x);
      return worst;
    }
    prior = std::move(stage_x);
  }
}
}  // namespace

int vice_upscale_noisy(const unsigned char* in, int w, int h, int ch, int scale,
                       unsigned char* out, double eps) {
  // Finiteness, not just sign: a NaN eps makes every comparison in the
  // soft-threshold false, so the data term collapses and the call silently
  // returns a regularized blur with rc=0. Reject it at the boundary.
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3 && scale != 4 && scale != 8) || !valid_eps(eps))
    return -1;
  const int ow = w * scale;
  std::vector<double> lr((size_t)w * h), x;
  double worst = 0.0;
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c];
    worst = std::max(worst, noisy_channel(lr, w, h, scale, x, noisy_params(eps)));
    write_plane_rounded<unsigned char, 255>(x, ow, h * scale, ch, c, 1.0, out);
  }
  g_last_residual = worst;
  return 0;
}

// ABI v10: tiled noise-tolerant reconstruction. Same trade as vice_upscale_noisy
// (no exact block sums) with the ranged contract: the caller supplies the global
// per-channel clamp range so tiles stitch against a whole-image run.
int vice_upscale_ranged_noisy(const unsigned char* in, int w, int h, int ch, int scale,
                              unsigned char* out, double eps, const double* clamp_lo_hi,
                              double shot_a, double shot_b, double shot_k) {
  // shot_k > 0 selects the signal-dependent form; k == 0 is the scalar one.
  // Both are validated regardless, so a caller cannot smuggle a NaN through the
  // unused branch and have it reach the soft threshold later. Finite inputs can
  // still overflow the derived threshold (a·255+b or k·sqrt(...) → +inf), which
  // would zero every residual and return rc=0 looking successful. That check
  // only applies to the branch that reads a/b: the documented scalar form
  // (k = 0) must not be rejected because an unused coefficient overflows.
  const bool shot_form = shot_k > 0.0;
  if (!in || !out || !clamp_lo_hi || !dims_fit_int(w, h, scale) ||
      (ch != 1 && ch != 3 && ch != 4) || (scale != 2 && scale != 3 && scale != 4) ||
      !valid_eps(eps) || !valid_eps(shot_a) || !valid_eps(shot_b) || !std::isfinite(shot_k) ||
      shot_k < 0.0 ||
      (shot_form && (!std::isfinite(shot_a * 255.0 + shot_b) ||
                     !std::isfinite(shot_k * std::sqrt(shot_a * 255.0 + shot_b)))))
    return -1;
  // Same domain rule as vice_upscale_ranged_u16 (which bounds 0..65535): the
  // 8-bit entries work in 0..255 level units, so a range outside that is a
  // caller bug, not a clamp to honour.
  for (int c = 0; c < ch; c++)
    if (!valid_range(clamp_lo_hi[(size_t)c * 2], clamp_lo_hi[(size_t)c * 2 + 1]) ||
        clamp_lo_hi[(size_t)c * 2] < 0.0 || clamp_lo_hi[(size_t)c * 2 + 1] > 255.0)
      return -1;
  const int ow = w * scale;
  std::vector<double> lr((size_t)w * h), x;
  double worst = 0.0;
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c];
    const double range[2] = {clamp_lo_hi[(size_t)c * 2], clamp_lo_hi[(size_t)c * 2 + 1]};
    const vice::NoisyParams p =
        shot_k > 0.0 ? shot_params(shot_a, shot_b, shot_k) : noisy_params(eps);
    worst = std::max(worst, noisy_channel(lr, w, h, scale, x, p, range));
    write_plane_rounded<unsigned char, 255>(x, ow, h * scale, ch, c, 1.0, out);
  }
  g_last_residual = worst;
  return 0;
}

int vice_upscale_noisy_u16(const unsigned short* in, int w, int h, int ch, int scale,
                           unsigned short* out, double eps) {
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3 && scale != 4 && scale != 8) || !valid_eps(eps))
    return -1;
  const int ow = w * scale;
  std::vector<double> lr((size_t)w * h), x;
  double worst = 0.0;
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c] / 257.0;
    worst = std::max(worst, noisy_channel(lr, w, h, scale, x, noisy_params(eps / 257.0)));
    write_plane_rounded<unsigned short, 65535>(x, ow, h * scale, ch, c, 257.0, out);
  }
  g_last_residual = worst;
  return 0;
}

// Tiled-reconstruction entry: identical to vice_upscale per channel except
// the clamp range is caller-supplied (global channel range) instead of
// tile-local. Scales 2, 3, 4 (4 staged, matching vice_upscale).
int vice_upscale_ranged(const unsigned char* in, int w, int h, int ch, int scale,
                        unsigned char* out, const double* clamp_lo_hi) {
  if (!in || !out || !clamp_lo_hi || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3 && scale != 4))
    return -1;
  for (int c = 0; c < ch; c++)
    if (!valid_range(clamp_lo_hi[(size_t)c * 2], clamp_lo_hi[(size_t)c * 2 + 1]) ||
        clamp_lo_hi[(size_t)c * 2] < 0.0 || clamp_lo_hi[(size_t)c * 2 + 1] > 255.0)
      return -1;
  const int ow = w * scale;
  double worst = 0.0;
  std::vector<double> lr(static_cast<size_t>(w) * h);
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c];
    const double range[2] = {clamp_lo_hi[(size_t)c * 2], clamp_lo_hi[(size_t)c * 2 + 1]};
    worst = std::max(worst, upscale_channel(lr, w, h, scale, out, ow, ch, c, range));
  }
  g_last_residual = worst;
  return 0;
}

// Hierarchical progressive upscale (2, 4, or 8): float64 staging through
// 2x steps, each projecting against the input; integer-exact block
// quantization applies once, at the final scale, against source bytes.
int vice_upscale_progressive(const unsigned char* in, int w, int h, int ch, int scale,
                             unsigned char* out) {
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 4 && scale != 8))
    return -1;
  const int ow = w * scale;
  double worst = 0.0;
  std::vector<double> lr(static_cast<size_t>(w) * h);
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c];
    // upscale_channel owns the constant fast path and the 2 vs 4/8 stage split,
    // so this entry is the same reconstruction with a narrower scale set.
    worst = std::max(worst, upscale_channel(lr, w, h, scale, out, ow, ch, c, nullptr));
  }
  g_last_residual = worst;
  return 0;
}

// ABI v11: tiled progressive entry. Identical to vice_upscale_progressive
// except the per-channel clamp range is caller-supplied (global byte units),
// so tiles at 4x/8x stitch bit-exactly against a whole-image run.
int vice_upscale_ranged_progressive(const unsigned char* in, int w, int h, int ch, int scale,
                                    unsigned char* out, const double* clamp_lo_hi) {
  if (!in || !out || !clamp_lo_hi || !dims_fit_int(w, h, scale) ||
      (ch != 1 && ch != 3 && ch != 4) || (scale != 2 && scale != 4 && scale != 8))
    return -1;
  for (int c = 0; c < ch; c++)
    if (!valid_range(clamp_lo_hi[(size_t)c * 2], clamp_lo_hi[(size_t)c * 2 + 1]) ||
        clamp_lo_hi[(size_t)c * 2] < 0.0 || clamp_lo_hi[(size_t)c * 2 + 1] > 255.0)
      return -1;
  const int ow = w * scale;
  double worst = 0.0;
  std::vector<double> lr(static_cast<size_t>(w) * h);
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c];
    const double range[2] = {clamp_lo_hi[(size_t)c * 2], clamp_lo_hi[(size_t)c * 2 + 1]};
    worst = std::max(worst, upscale_channel(lr, w, h, scale, out, ow, ch, c, range));
  }
  g_last_residual = worst;
  return 0;
}

int vice_upscale_burst(const unsigned char* const* in, int n, int w, int h, int ch, int scale,
                       unsigned char* out, const double* shifts_or_null) {
  if (!in || !out || n < 1 || n > INT_MAX / 2 || !dims_fit_int(w, h, scale) ||
      (ch != 1 && ch != 3 && ch != 4) || (scale != 2 && scale != 4))
    return -1;
  for (int k = 0; k < n; k++)
    if (!in[k]) return -1;
  if (shifts_or_null)
    for (int k = 0; k < n * 2; k++)
      if (!std::isfinite(shifts_or_null[k])) return -1;
  const int ow = w * scale;
  double worst = 0.0;
  // Registration is a property of the scene, not of a channel: estimate it once
  // on luma (or the single plane for grayscale) and fuse every channel with the
  // same shifts and kept set. Oracle shifts (probes) skip estimation entirely.
  vice::BurstRegistration registration;
  if (shifts_or_null) {
    registration.shifts.push_back({0.0, 0.0, 1.0});
    for (int k = 1; k < n; k++)
      registration.shifts.push_back(
          {shifts_or_null[(size_t)k * 2], shifts_or_null[(size_t)k * 2 + 1], 1.0});
    for (int k = 0; k < n; k++) registration.keep.push_back(k);
    registration.estimated = false;
  } else {
    std::vector<std::vector<double>> luma((size_t)n, std::vector<double>((size_t)w * h));
    for (int k = 0; k < n; k++)
      for (int i = 0; i < w * h; i++) {
        const size_t base = (size_t)i * ch;
        const unsigned char* px = &in[k][base];
        luma[(size_t)k][(size_t)i] =
            ch == 1 ? px[0] : 0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2];
      }
    registration = vice::estimate_registration(luma, w, h, scale, 0.05);
  }
  // Reference frame drives quantization targets (block sums match frame 0).
  std::vector<double> lr0(static_cast<size_t>(w) * h);
  for (int c = 0; c < ch; c++) {
    std::vector<std::vector<double>> frames((size_t)n, std::vector<double>((size_t)w * h));
    for (int k = 0; k < n; k++)
      for (int i = 0; i < w * h; i++) frames[(size_t)k][(size_t)i] = in[k][(size_t)i * ch + c];
    for (int i = 0; i < w * h; i++) lr0[(size_t)i] = in[0][(size_t)i * ch + c];
    auto b = vice::reconstruct_burst(frames, w, h, scale, VICE_ITERS, registration);
    worst = std::max(worst, b.residual_vs_ref);
    const int s2 = scale * scale;
    quantize_channel_blocks<unsigned char, 255>(
        b.x, w, h, scale, ow, ch, c, [](double v) { return v; },
        [&](int by, int bx) { return static_cast<double>(s2) * lr0[(size_t)by * w + bx]; }, out);
  }
  g_last_residual = worst;
  return 0;
}

namespace {
template <typename Sample>
void plane_ranges(const Sample* p, size_t n, int ch, double* out) {
  const double maxv = sizeof(Sample) == 1 ? 255.0 : 65535.0;
  for (int c = 0; c < ch; c++) {
    double lo = maxv, hi = 0.0;
    for (size_t i = (size_t)c; i < n; i += (size_t)ch) {
      const double v = (double)p[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    out[c * 2] = lo;
    out[c * 2 + 1] = hi;
  }
}

bool request_fields_ok(const vice_request* r) {
  if (!r || !r->in || !r->out) return false;
  if (!dims_fit_int(r->w, r->h, r->scale)) return false;
  if (r->ch != 1 && r->ch != 3 && r->ch != 4) return false;
  if (r->scale != 2 && r->scale != 3 && r->scale != 4 && r->scale != 8) return false;
  if (r->mode != VICE_MODE_EXACT && r->mode != VICE_MODE_NOISY && r->mode != VICE_MODE_PSF)
    return false;
  const unsigned all = VICE_REQ_TILED | VICE_REQ_STAGED | VICE_REQ_BURST | VICE_REQ_DEPTH16;
  if (r->flags & ~all) return false;
  if (r->frames < 0) return false;
  // Every double is checked regardless of mode: a non-finite value must never
  // reach a soft threshold or a blur, even through a field the mode ignores.
  if (!std::isfinite(r->eps) || r->eps < 0.0) return false;
  if (!std::isfinite(r->shot_a) || !std::isfinite(r->shot_b) || !std::isfinite(r->shot_k) ||
      r->shot_a < 0.0 || r->shot_b < 0.0 || r->shot_k < 0.0)
    return false;
  if (!std::isfinite(r->sigma) || r->sigma < 0.0) return false;
  if (!std::isfinite(r->eta2) || r->eta2 < 0.0) return false;
  return true;
}
}  // namespace

vice_result vice_run(const vice_request* r) {
  vice_result out{-1, -1.0, 0};
  if (!request_fields_ok(r)) return out;

  const bool tiled = (r->flags & VICE_REQ_TILED) != 0;
  const bool staged = (r->flags & VICE_REQ_STAGED) != 0;
  const bool burst = (r->flags & VICE_REQ_BURST) != 0;
  const bool d16 = (r->flags & VICE_REQ_DEPTH16) != 0;
  // A ranged shape needs the caller's global clamp range. When omitted, derive
  // the observation's own per-channel range, which is what the whole-image
  // entries use and therefore keeps tiled == whole. Derived lazily, inside a
  // branch that has already validated its shape: a rejected combination (e.g.
  // DEPTH16 over an 8-bit buffer) must not read the input at all.
  double derived[8];
  bool derived_ready = false;
  auto clamp_for = [&](bool use16) -> const double* {
    if (r->clamp_lo_hi) return r->clamp_lo_hi;
    if (!derived_ready) {
      const size_t samples = (size_t)r->w * r->h * r->ch;
      if (use16) plane_ranges(static_cast<const uint16_t*>(r->in), samples, r->ch, derived);
      else plane_ranges(static_cast<const unsigned char*>(r->in), samples, r->ch, derived);
      derived_ready = true;
    }
    return derived;
  };

  int rc = -1;
  unsigned applied = (unsigned)r->mode;
  if (r->mode == VICE_MODE_PSF) {
    if (tiled || staged || burst || d16) return out;
    const int iters = r->iters <= 0 ? 16 : r->iters;
    const double eta2 = r->eta2 <= 0.0 ? vice::PSF_ETA2_DEFAULT : r->eta2;
    rc = vice_upscale_psf(static_cast<const unsigned char*>(r->in), r->w, r->h, r->ch, r->scale,
                          static_cast<unsigned char*>(r->out), r->sigma, iters, eta2);
    if (rc == 0) out.residual = vice_psf_last_residual();
  } else if (r->mode == VICE_MODE_NOISY) {
    if (burst) return out;
    if (d16 && (tiled || staged)) return out;  // no tiled 16-bit noisy entry
    const double eps = r->shot_k > 0.0 ? 0.0 : r->eps;
    if (d16) {
      rc = vice_upscale_noisy_u16(static_cast<const uint16_t*>(r->in), r->w, r->h, r->ch, r->scale,
                                  static_cast<uint16_t*>(r->out), eps);
    } else if (tiled || r->shot_k > 0.0) {
      rc = vice_upscale_ranged_noisy(static_cast<const unsigned char*>(r->in), r->w, r->h, r->ch,
                                     r->scale, static_cast<unsigned char*>(r->out), eps,
                                     clamp_for(false), r->shot_a, r->shot_b, r->shot_k);
    } else {
      rc = vice_upscale_noisy(static_cast<const unsigned char*>(r->in), r->w, r->h, r->ch, r->scale,
                              static_cast<unsigned char*>(r->out), eps);
    }
    if (rc == 0) out.residual = vice_last_residual();
  } else if (burst) {
    if (d16 || staged || tiled || (r->scale != 2 && r->scale != 4) || r->frames < 1) return out;
    const auto* table = static_cast<const unsigned char* const*>(r->in);
    if (r->frames > INT_MAX / 2) return out;
    rc = vice_upscale_burst(table, r->frames, r->w, r->h, r->ch, r->scale,
                            static_cast<unsigned char*>(r->out), r->shifts);
    if (rc == 0) out.residual = vice_last_residual();
    applied |= VICE_REQ_BURST;
  } else if (d16) {
    if (staged) applied |= VICE_REQ_STAGED;  // the u16 entries stage 4/8 internally
    if (tiled) {
      rc = vice_upscale_ranged_u16(static_cast<const uint16_t*>(r->in), r->w, r->h, r->ch, r->scale,
                                   static_cast<uint16_t*>(r->out), clamp_for(true));
      applied |= VICE_REQ_TILED;
    } else {
      rc = vice_upscale_u16(static_cast<const uint16_t*>(r->in), r->w, r->h, r->ch, r->scale,
                            static_cast<uint16_t*>(r->out));
    }
    applied |= VICE_REQ_DEPTH16;
    if (rc == 0) out.residual = vice_last_residual();
  } else if (tiled) {
    if (staged || r->scale == 8) {
      rc = vice_upscale_ranged_progressive(static_cast<const unsigned char*>(r->in), r->w, r->h,
                                           r->ch, r->scale, static_cast<unsigned char*>(r->out),
                                           clamp_for(false));
      applied |= VICE_REQ_STAGED;
    } else {
      rc = vice_upscale_ranged(static_cast<const unsigned char*>(r->in), r->w, r->h, r->ch,
                               r->scale, static_cast<unsigned char*>(r->out), clamp_for(false));
    }
    applied |= VICE_REQ_TILED;
    if (rc == 0) out.residual = vice_last_residual();
  } else if (staged) {
    rc = vice_upscale_progressive(static_cast<const unsigned char*>(r->in), r->w, r->h, r->ch,
                                  r->scale, static_cast<unsigned char*>(r->out));
    applied |= VICE_REQ_STAGED;
    if (rc == 0) out.residual = vice_last_residual();
  } else {
    rc = vice_upscale(static_cast<const unsigned char*>(r->in), r->w, r->h, r->ch, r->scale,
                      static_cast<unsigned char*>(r->out));
    if (rc == 0) out.residual = vice_last_residual();
  }

  out.status = rc;
  out.applied = applied;
  if (rc != 0) out.residual = -1.0;
  return out;
}

unsigned vice_capabilities(void) {
  return VICE_CAP_SCALE_2 | VICE_CAP_SCALE_3 | VICE_CAP_SCALE_4 | VICE_CAP_SCALE_8 |
         VICE_CAP_NOISY | VICE_CAP_PSF | VICE_CAP_DEPTH16 | VICE_CAP_TILED | VICE_CAP_STAGED |
         VICE_CAP_BURST;
}

double vice_last_residual(void) { return g_last_residual; }

namespace vice {
// H9 driver: sRGB bytes → linear×255 working planes → per-channel IBP
// staging (mirrors upscale_channel's scale policy) → sRGB float → exact
// quantization against sRGB source bytes.
double linear_upscale(const unsigned char* in, int w, int h, int ch, int scale,
                      unsigned char* out, int iters) {
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3 && scale != 4) || iters < 0)
    return -1.0;
  const int n = w * h, ow = w * scale;
  const int planes = ch;
  std::vector<std::vector<double>> LR((size_t)planes, std::vector<double>((size_t)n));
  for (int i = 0; i < n; i++)
    for (int c = 0; c < ch; c++)
      LR[(size_t)c][(size_t)i] = srgb_to_linear(in[(size_t)i * ch + c] / 255.0) * 255.0;
  std::vector<std::vector<double>> HR((size_t)planes);
  double worst = 0.0;
  const vice::DeblockParams deblock{kDeblockEta3, 0.5};
  for (int c = 0; c < ch; c++) {
    if (scale == 4) {
      auto p = vice::reconstruct_progressive(LR[(size_t)c], w, h, 4, iters, nullptr, &deblock);
      for (const auto& st : p.stages) worst = std::max(worst, st.residual_vs_y);
      HR[(size_t)c] = std::move(p.final);
    } else {
      auto r = vice::reconstruct_ibp(LR[(size_t)c], w, h, scale, iters, nullptr, nullptr, &deblock);
      worst = r.residuals.back();
      HR[(size_t)c] = std::move(r.x);
    }
  }
  const int s2 = scale * scale;
  for (int c = 0; c < ch; c++) {
    quantize_channel_blocks<unsigned char, 255>(
        HR[(size_t)c], w, h, scale, ow, ch, c,
        [](double v) { return linear_to_srgb(v / 255.0) * 255.0; },
        [&](int by, int bx) {
          return static_cast<double>(s2) * in[((size_t)by * w + bx) * ch + c];
        },
        out);
  }
  return worst;
}
}  // namespace vice

namespace vice {
// H8 driver: product-shape upscale with per-channel H6 auto budgets.
// Scales 2,3 (direct); per-channel clamp from the observation, exact-sum
// quantization per channel — the same contract as vice_upscale, so RGB
// exact block sums hold by construction.
AutoImageResult upscale_auto_rgb(const unsigned char* in, int w, int h, int ch, int scale,
                                 unsigned char* out, const AutoIters& policy) {
  AutoImageResult res;
  if (!in || !out || !dims_fit_int(w, h, scale) || (ch != 1 && ch != 3 && ch != 4) ||
      (scale != 2 && scale != 3))
    return res;
  const int ow = w * scale;
  std::vector<double> lr((size_t)w * h);
  double worst = 0.0;
  for (int c = 0; c < ch; c++) {
    for (int i = 0; i < w * h; i++) lr[(size_t)i] = in[(size_t)i * ch + c];
    auto r = vice::reconstruct_ibp_auto(lr, w, h, scale, policy);
    worst = std::max(worst, r.residuals.back());
    res.iters_used[c] = r.iters_used;
    const int s2 = scale * scale;
    quantize_channel_blocks<unsigned char, 255>(
        r.x, w, h, scale, ow, ch, c, [](double v) { return v; },
        [&](int by, int bx) { return static_cast<double>(s2) * lr[(size_t)by * w + bx]; }, out);
  }
  res.residual = worst;
  return res;
}
}  // namespace vice