#pragma once
#include <vector>

namespace vice {

// Deterministic LR descriptors needed for regularization maps (port of the
// TS reference subset actually used: edge confidence, alias risk, local
// range). Conventions match research/ref/descriptors.ts exactly:
// gradients in levels/px, normalized fields in [0,1], 3x3 clamped windows.

struct DescFields {
  int w = 0, h = 0;
  std::vector<double> edge;   // coh * min(1,|g|/32)
  std::vector<double> alias;  // hf * (1-coh) * min(1,var/1600)
  std::vector<double> lo;     // 3x3 min (overshoot reference)
  std::vector<double> hi;     // 3x3 max (overshoot reference)
  std::vector<double> var;    // 3x3 variance; filled only when requested
};

DescFields compute_descriptors(const std::vector<double>& lr, int w, int h,
                               bool need_var = false);


// H10 artifact analysis (experimental): JPEG-style block grids show up as
// periodic spikes in adjacent-pixel differences at multiples of 8. The
// ratio of boundary-mean to interior-mean absolute difference is ~1.0 on
// clean content and well above it on blocky content; the present-gate
// keeps the deblock response inert unless the evidence clears threshold.
// Grid is assumed aligned (decoded bitmaps); offset grids are follow-up.
struct ArtifactStats {
  bool jpeg_present = false;
  double jpeg_strength = 0.0;  // 0 when absent; excess ratio above threshold
  double block_ratio_h = 1.0;
  double block_ratio_v = 1.0;
  int phase_x = 0;             // [0..7] offset maximizing boundary ratio
  int phase_y = 0;             // [0..7] offset maximizing boundary ratio
};

inline constexpr double JPEG_RATIO_THRESHOLD = 1.35;

ArtifactStats analyze_artifacts(const std::vector<double>& lr, int w, int h);

}  // namespace vice
