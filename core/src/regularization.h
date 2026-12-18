#pragma once
#include <vector>
#include "descriptors.h"

namespace vice {

// Structured regularization port (research/ref/regularization.ts).
// R_freq = alias-weighted Laplacian energy, R_edge = edge-weighted local
// overshoot. Explicit projected-gradient step inside the IBP loop.
// Box/noisy path default: R_edge-only (ETA1=0, ETA2=0.50) — measured on the
// Kodak corpus, see the retune note below; R_freq is content-dependent,
// reference-only. The opt-in PSF path uses its own smaller penalty
// (PSF_ETA2_DEFAULT=0.10 in psf.h) because its forward model already constrains
// edge overshoot.

// Stability-bounded fixed steps: worst-case single-pass move stays to a few
// levels; smooth content moves <0.5 levels (tested).
//
// ETA2 RETUNED 2026-11 (was 0.05) on the 24-image Kodak corpus via
// tools/eval/bench-photos.mjs, LR = box downsample of the truth:
//   eta2  0.05  0.20  0.35  0.50  0.75  1.00  2.00  3.00
//   2x   +0.00 +0.08 +0.13 +0.15 +0.16 +0.16 +0.15 -0.19  (dB vs 0.05)
//   4x   +0.00 +0.08 +0.12 +0.13 +0.15 +0.16 +0.15 -0.18
// No image regressed beyond -0.05 dB at any value up to 2.0 (24/24 held);
// ringing (mean overshoot beyond the truth's 3x3 range) fell 3.4x at 2x and
// 1.3x at 4x. 0.5 is the conservative middle of the plateau: the response is
// flat from 0.5 to 2.0 and collapses by 3.0, so the shipped value keeps a 6x
// margin from the cliff. ETA1 (R_freq) stays 0 — H5 killed it.
inline constexpr double REG_ETA1_DEFAULT = 0.0;
/* Experiment hook: normal builds use 0.50. Variant builds override this with
 * -DVICE_REG_ETA2=n to measure the penalty's contribution; the default is
 * unchanged, so shipped output is bit-identical. */
#ifndef VICE_REG_ETA2
#define VICE_REG_ETA2 0.50
#endif
inline constexpr double REG_ETA2_DEFAULT = VICE_REG_ETA2;

// Killed hypothesis H5 (gated R_freq revival, 2026-10-12, verdict: KILLED).
// Proposal: re-admit R_freq only where alias evidence is strong and edge
// evidence weak (gate g = alias²·(1−edge)), capped at ±0.25 levels/pass,
// keeping the R_edge term untouched and the product default at eta1=0.
// Measurements on synthetics (vice_tests FREQ probes, since removed):
// zone-plate aliased-ring gate activation 0.018, Nyquist cross-hatch 0.012
// (admission threshold for relevance: mean activation > 0.05); gated output
// bit-identical to baseline on step/ripple/texture (eg == eb exactly);
// texture PSNR +0.01 dB (noise). The gate is correctly selective but the
// admitting set is two orders of magnitude too small to move any photo
// metric, and the cap bounds total movement to ~1 level where it does fire.
// Loosening the gate re-admits the content-dependence that removed R_freq
// from product in the first place. Revival would need photo-scale evidence
// of a large admitting set — this experiment says not to bother.
// Full record belongs in research/falsification.md (local-only).

struct RegMaps {
  int hw = 0, hh = 0;
  std::vector<double> wFreq;
  std::vector<double> vEdge;
  std::vector<double> loHR;
  std::vector<double> hiHR;
};

// 5-point discrete Laplacian, replicate edges.
std::vector<double> laplacian(const std::vector<double>& d, int w, int h);
// Allocation-free variant: out is resized only when it does not already
// match d.size(); identical arithmetic and word order as laplacian().
void laplacian_into(const std::vector<double>& d, int w, int h, std::vector<double>& out);

// Static penalty maps from the LR observation (geometry is fixed).
// need_freq = false skips the R_freq weight map (wFreq stays empty): the
// product path runs eta1 = 0 and never reads it, so building a full HR plane
// for it was pure memory (one plane, ~38MB at a 4x tile) and construction time.
// regularization_step rejects eta1 != 0 when the map was skipped.
RegMaps regularization_maps(const std::vector<double>& lr, int lw, int lh, int s,
                            bool need_freq = true, DescFields* desc_out = nullptr);

// Scratch space for the eta1 (R_freq) path so the IBP inner loop can stay
// allocation-free: buffers are grown once per reconstruct call and reused
// across passes. Same float arithmetic as the allocating overload.
struct RegScratch {
  std::vector<double> lap;
  std::vector<double> weighted;
  std::vector<double> lap2;
};

// Explicit gradient step on R_freq + R_edge; returned correction is
// SUBTRACTED from (x + correction) before clamp+project.
void regularization_step(const std::vector<double>& x, int w, int h, const RegMaps& m,
                         double eta1, double eta2, std::vector<double>& out);
// Inner-loop variant: reuses scratch; float-bit-identical to the overload
// above for identical inputs.
void regularization_step(const std::vector<double>& x, int w, int h, const RegMaps& m,
                         double eta1, double eta2, std::vector<double>& out, RegScratch& scratch);
std::vector<double> regularization_step(const std::vector<double>& x, int w, int h, const RegMaps& m,
                                        double eta1, double eta2);

// H10 deblock response (experimental): explicit correction pulling pixels
// adjacent to 8-grid boundaries toward their across-boundary neighbor,
// scaled by eta3·strength and capped per pixel at ±block_cap levels. With
// eta3=0 or strength=0 the correction is exactly +0.0 everywhere, so the
// gated-off path is bit-identical to no correction. Kill criteria live in
// vice_tests (H10 gates) and ibp.h.
struct DeblockParams {
  double eta3 = 0.0;
  double block_cap = 0.25;
};

void deblock_correction(const std::vector<double>& x, int w, int h, int s,
                        double strength, const DeblockParams& p,
                        int phase_x, int phase_y, std::vector<double>& out);
std::vector<double> deblock_correction(const std::vector<double>& x, int w, int h, int s,
                                       double strength, const DeblockParams& p,
                                       int phase_x = 0, int phase_y = 0);

}  // namespace vice
