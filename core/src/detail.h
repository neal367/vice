#pragma once
#include <vector>

#include "descriptors.h"

namespace vice {

// Local-variance-calibrated null-space detail prior (applied at the end of the
// final IBP stage and before the exact quantizer on the product path; reuses
// the descriptors computed for the regularization maps).
//
// Every s×s HR block is pinned to its LR sample by the box projection, but
// the within-block detail is a prior choice. The IBP loop adds +0.18 dB over
// its Lanczos-3 initializer; the remaining error is almost entirely null
// space. Calibrating the detail amplitude against local LR variance recovers
// another ~0.10 dB on the Kodak box gate at 2× and ~0.05 dB at 4×:
//
//   raw  = clamp(0.8874 + 0.0002 * local 3×3 LR variance, 0, 1.6)
//   gain = 1 + 0.8 * (raw - 1)
//   x_i  = clamp(base + gain * (x_i - base),
//                local 3×3 LR min - margin, local 3×3 LR max + margin)
//
// where base is the block's LR sample and margin = 20 · edge descriptor
// (coherence × gradient/32), so coherent edges may overshoot the local LR
// range while flat/noisy areas stay guarded. A low-variance neighborhood
// shrinks interpolated detail toward the block mean (suppressing ringing /
// extraneous detail); a textured neighborhood keeps or expands it. The
// local-range guard bounds expansion, and the block's sum is restored exactly
// by the integer exact quantizer that follows.
//
// This is deterministic, training-free, and local (3×3 LR support plus the
// descriptor's 3×3 window), so tiled and whole-image runs stay bit-exact with
// the studio's halo.
void calibrate_detail(std::vector<double>& x, const std::vector<double>& lr,
                      int lw, int lh, int s);
// Same prior reusing the descriptors already computed for the regularization
// maps (avoids a second LR descriptor pass on the product path).
void calibrate_detail_from_desc(std::vector<double>& x, const std::vector<double>& lr,
                                int lw, int lh, int s, const DescFields& desc);

}  // namespace vice
