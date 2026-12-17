#pragma once
#include <vector>

#include "descriptors.h"

namespace vice {

// Experiment hook: post-detail local-range guard allowance in levels per unit
// of edge descriptor. Product default is 0 (tight local 3x3 LR range).
#ifndef VICE_DETAIL_EDGE_MARGIN
#define VICE_DETAIL_EDGE_MARGIN 0.0
#endif

// Local-variance-calibrated null-space detail prior (applied at the end of the
// final IBP stage and before the exact quantizer on the product path; reuses
// the descriptors computed for the regularization maps).
//
// Every s×s HR block is pinned to its LR sample by the box projection, but
// the within-block detail is a prior choice. The IBP loop adds +0.18 dB over
// its Lanczos-3 initializer; the remaining error is almost entirely null
// space. Calibrating the detail amplitude against local LR variance recovers
// another ~0.12 dB on the Kodak box gate at 2× and ~0.07 dB at 4× (including
// the tight post-detail guard):
//
//   raw  = clamp(0.8874 + 0.0002 * local 3×3 LR variance, 0, 1.6)
//   gain = 1 + 0.8 * (raw - 1)
//   x_i  = clamp(base + gain * (x_i - base),
//                local 3×3 LR min, local 3×3 LR max)
//
// where base is the block's LR sample and margin = kEdgeMargin · edge
// descriptor (default kEdgeMargin = 0: the pre-prior loop's R_edge guard owns
// overshoot, not a post-loop allowance). A low-variance neighborhood shrinks
// interpolated detail toward the block mean (suppressing ringing / extraneous
// detail); a textured neighborhood keeps or expands it. The tight local-range
// guard bounds expansion, and the block's sum is restored exactly by the
// integer exact quantizer that follows.
//
// 16-bit sources carry detail below the 8-bit level grid. When
// preserve_sublevel is set, a block whose 3x3 LR neighborhood contains any
// non-integer (sub-level) sample keeps gain >= 1 instead of shrinking that
// detail toward the block mean; blocks made only of exact 8-bit levels keep
// the calibrated law unchanged. Detection is local (same 3x3 halo), so tiled
// and whole-image runs stay bit-exact.
//
// This is deterministic, training-free, and local (3×3 LR support plus the
// descriptor's 3×3 window), so tiled and whole-image runs stay bit-exact with
// the studio's halo. Scale-specific strength, flat-block shrink, expansion,
// guard-range cap, eta2, extra stage-8 iteration, kernel footprints (Lanczos4/
// Kaiser init, Lanczos2/4 backprojection) and inside-block frequency/subblock
// attenuation all measured neutral or worse at 4×/8× (baseline 24.988 PSNR /
// 0.889 ring); the 8× gap is predictive-prior-limited, not a knob.
void calibrate_detail(std::vector<double>& x, const std::vector<double>& lr,
                      int lw, int lh, int s, bool preserve_sublevel = false);
// Same prior reusing the descriptors already computed for the regularization
// maps (avoids a second LR descriptor pass on the product path).
void calibrate_detail_from_desc(std::vector<double>& x, const std::vector<double>& lr,
                                int lw, int lh, int s, const DescFields& desc,
                                bool preserve_sublevel = false);

}  // namespace vice
