#include "detail.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vice {

namespace {
// Calibrated on the 24-image Kodak box gate (2x/4x) and cross-checked on a
// held-out split: raw gain = clamp(0.8874 + 0.0002 * var, 0, 1.6) rises from
// ~0.89 in flat LR to the cap in strong texture. The 0.8 strength keeps the
// blur sensitivity row neutral while preserving the box gain (the full-strength
// prior loses ~0.05 dB on one blurred image).
constexpr double kGainBase = 0.8874;
constexpr double kGainVar = 0.0002;
constexpr double kGainMax = 1.6;
constexpr double kStrength = 0.8;
constexpr double kEdgeMargin = 20.0;
}  // namespace

void calibrate_detail_from_desc(std::vector<double>& x, const std::vector<double>& lr,
                                int lw, int lh, int s, const DescFields& desc) {
  if (lw <= 0 || lh <= 0 || s <= 0 || lr.size() < static_cast<size_t>(lw) * lh ||
      desc.var.size() < static_cast<size_t>(lw) * lh ||
      desc.lo.size() < static_cast<size_t>(lw) * lh ||
      desc.hi.size() < static_cast<size_t>(lw) * lh ||
      desc.edge.size() < static_cast<size_t>(lw) * lh)
    throw std::invalid_argument("calibrate_detail: bad observation geometry");
  const int hw = lw * s;
  const int hh = lh * s;
  if (x.size() != static_cast<size_t>(hw) * hh)
    throw std::invalid_argument("calibrate_detail: plane does not match scale");

  for (int by = 0; by < lh; by++) {
    for (int bx = 0; bx < lw; bx++) {
      const size_t center = static_cast<size_t>(by) * lw + bx;
      double var = desc.var[center];
      if (var < 0.0) var = 0.0;
      double raw = kGainBase + kGainVar * var;
      if (raw < 0.0) raw = 0.0;
      if (raw > kGainMax) raw = kGainMax;
      const double gain = 1.0 + kStrength * (raw - 1.0);

      // Coherent edges may overshoot the 3x3 LR range: the guard relaxes by
      // up to 20 levels proportional to the edge descriptor (coh*gm/32).
      const double margin = kEdgeMargin * desc.edge[center];
      double glo = desc.lo[center] - margin;
      if (glo < 0.0) glo = 0.0;
      double ghi = desc.hi[center] + margin;
      if (ghi > 255.0) ghi = 255.0;

      const double base = lr[center];
      for (int dy = 0; dy < s; dy++) {
        const size_t row = static_cast<size_t>(by * s + dy) * hw + bx * s;
        for (int dx = 0; dx < s; dx++) {
          const size_t i = row + dx;
          double v = base + gain * (x[i] - base);
          if (v < glo) v = glo;
          else if (v > ghi) v = ghi;
          x[i] = v;
        }
      }
    }
  }
}

void calibrate_detail(std::vector<double>& x, const std::vector<double>& lr,
                      int lw, int lh, int s) {
  if (lw <= 0 || lh <= 0 || s <= 0 || lr.size() < static_cast<size_t>(lw) * lh)
    throw std::invalid_argument("calibrate_detail: bad observation geometry");
  const int hw = lw * s;
  const int hh = lh * s;
  if (x.size() != static_cast<size_t>(hw) * hh)
    throw std::invalid_argument("calibrate_detail: plane does not match scale");
  const DescFields desc = compute_descriptors(lr, lw, lh, /*need_var=*/true);
  calibrate_detail_from_desc(x, lr, lw, lh, s, desc);
}

}  // namespace vice
