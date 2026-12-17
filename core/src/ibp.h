#pragma once
#include <vector>
#include "kernels.h"
#include "regularization.h"

namespace vice {

struct IbpResult {
  std::vector<double> x;  // (lw*s)×(lh*s)
  std::vector<double> residuals;
  int iters_used = 0;  // passes actually run (== iters for reconstruct_ibp)
};

// H6 (adaptive iteration count, experimental): fixed ITERS=4 may waste
// passes on easy content and starve hard content. The auto policy runs at
// least min_iters, at most max_iters, stopping early only on a strictly
// improving stall. Kill criteria: K1 no PSNR/residual regression vs
// fixed-4 on step/texture/zoneplate synthetics; K2 measurable savings
// (fewer passes) on easy content or measurable gains on hard content —
// if auto == fixed-4 everywhere, it is complexity without benefit: kill.
// Product (api.cpp) stays on fixed reconstruct_ibp until H6 survives.
// Synthetic outcome 2026-10-12 (vice_tests H6 gates): SURVIVES — flat 2
// passes (saves 2), step 7 passes +18.06 dB (47.62→65.68), texture −0.03 dB
// within the −0.05 program tolerance, forced-4 bit-identical to fixed-4.
// PHOTO-SCALE RESULT 2026-11 (24 Kodak images, 2x, shipped defaults): KILLED.
// Mean PSNR +0.019 dB (29.262 -> 29.281), SSIM +0.0007 (0.8609 -> 0.8616), and
// the policy ran to its 8-pass ceiling on every image (mean 8.0, max 8) — so on
// real photographs it does not save passes, it doubles them (the product path
// runs 4) for a gain inside the noise. The synthetic gains it earned (+18 dB on
// a step) came from content with no texture to confuse the stall test; photos
// never reach the stall. Not wired, and not worth a photo-specific policy: this
// is the same "unobservable from the image" family as H11/H13.
// Reproduce: .scratch/probe/h689.mjs (experimental wasm, vice_exp_auto).
// Reusable scratch for consecutive reconstruction stages. Buffers are resized
// (not reallocated) when geometry changes; the arithmetic and accumulation
// order are unchanged, so staged output stays byte-identical.
struct IbpScratch {
  RegMaps maps;
  UpsamplePlan bilinear_plan;
  RegScratch reg_scratch;
  ArtifactStats art;
  std::vector<double> rlr, horiz_buf, corr, corrected, reg, dbl;
  bool has_deblock = false;
};

IbpResult reconstruct_ibp(const std::vector<double>& lr, int lw, int lh, int s, int iters,
                          const std::vector<double>* x0, const double* clamp_lo_hi,
                          const DeblockParams* deblock, IbpScratch& scratch,
                          bool apply_detail = false, bool preserve_sublevel = false);

struct AutoIters {
  int min_iters = 2;
  int max_iters = 8;
  double stall_rel_tol = 1e-6;  // stop when (prev-curr)/prev <= tol
};

IbpResult reconstruct_ibp_auto(const std::vector<double>& lr, int lw, int lh, int s,
                               const AutoIters& policy,
                               const std::vector<double>* x0 = nullptr,
                               const double* clamp_lo_hi = nullptr);

// H8 (per-channel adaptive budgets in RGB, experimental): after H7's kill,
// the surviving speed idea is pass allocation without any color transform —
// each channel runs the H6 auto-loop on its own stall, so flat channels
// stop early while structured channels run on. Exact sums hold per channel
// by construction (projection + integer-exact quantization unchanged).
// Kill criteria: K1 no PSNR regression vs fixed vice_upscale beyond −0.05
// on step/texture/chroma-texture; K2 net win — quality gain on structured
// content or fewer total passes on mixed/flat content; K3 residual < 1e-5
// and exact block sums. Scales 2,3 only in v1 (4/8 need policy threaded
// through progressive — follow-up). Product (vice_upscale) stays fixed
// until H8 survives photo-scale. Synthetic outcome 2026-10-12 (vice_tests
// H8 gates): SURVIVES — flat RGBA 8 vs 16 passes byte-identical; step
// budgets [7,7,7,2] (flat alpha stops early; gain evidence at float level
// in H6: +18 dB); texture +0.01, chroma −0.01 within −0.05; chroma budgets
// [8,2,8] (flat-zero green stops early).
// PHOTO-SCALE RESULT 2026-11: KILLED with H6 (its budgets are H6's policy per
// channel). The +0.019 dB measured at 2x is H8's own result; per-channel
// budgets only redistribute the same 8-pass ceiling. Channel asymmetry does
// exist (flat channels stop at 2) but on photographs no channel is flat enough
// often enough to matter.
struct AutoImageResult {
  double residual = -1.0;
  int iters_used[4] = {0, 0, 0, 0};
};

AutoImageResult upscale_auto_rgb(const unsigned char* in, int w, int h, int ch, int scale,
                                 unsigned char* out, const AutoIters& policy);

// H13 (noise-tolerant data term, evaluated 2026-11, verdict: SHELVED — the
// mechanism works, the parameter does not).
// The loop pins every block mean to the observation, so sensor noise is baked
// into the output. Replacing the exact constraint with |DHx - y| <= eps (soft
// threshold on the residual, plain rounding at the end) measured on the Kodak
// corpus at 2x, 12 images, PSNR vs clean truth:
//   noise sigma 4   27.63 -> 27.63 (eps 2: +0.02; larger eps: -0.15)
//   noise sigma 8   27.63 -> 27.96 (eps 4, 12 iters: +0.33)
//   noise sigma 16  24.77 -> 25.60 (eps 8, 12 iters: +0.83)
// On clean input eps=0 costs -0.02 dB. Cheap front-ends are worse where the
// noise is moderate (3x3 blur + engine -1.52 dB, median -1.90 at sigma 8) but
// blur matches the mode at sigma 16 (+0.92 vs +0.83).
// Two hard limits. (1) It is INCOMPATIBLE with the exact-sum guarantee: noise
// lives in the block means that the guarantee freezes. Attenuating only the
// within-block null space (which does preserve exact integer sums) gains
// exactly +0.00 dB at sigma 8 and -0.13 dB on clean input, so no
// guarantee-preserving denoise exists here. (2) eps cannot be estimated from
// the image: a calibrated MAD-of-laplacian estimator reads median 5.5 on CLEAN
// LR (p90 12.8, max 15.3) against 11.5 on true sigma 8 — the distributions
// overlap, so an automatic gate would fire on texture and suppress real
// detail. Shipping this needs an external noise level (EXIF ISO is the
// realistic source, or an explicit user toggle), plus a deliberate, documented
// exception to the range guarantee. Reproduce: .scratch/probe/noisecmp.mjs,
// atten.mjs, noiseest2.mjs.
//
// Guarded IBP: lanczos3 x0 (or explicit x0 when provided — used by staged
// progressive reconstruction), T passes of x ← Π(clamp(x + BilinearUp(y − DHx))).
// Clamp defaults to the observation range; an explicit [lo,hi] override keeps
// tiled reconstruction consistent with whole-image runs. Returns
// exact-range-space estimate (residual ~1e-12 in float64).
// deblock is experimental (H10): nullptr selects the legacy loop exactly;
// otherwise the gated deblock correction (zero unless JPEG evidence clears
// threshold) is applied alongside the regularization step.
IbpResult reconstruct_ibp(const std::vector<double>& lr, int lw, int lh, int s, int iters,
                           const std::vector<double>* x0 = nullptr,
                           const double* clamp_lo_hi = nullptr,
                           const DeblockParams* deblock = nullptr,
                           bool apply_detail = false, bool preserve_sublevel = false);

}  // namespace vice
