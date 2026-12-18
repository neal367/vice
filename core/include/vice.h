#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Vice deterministic reconstruction engine (C++ port of research/ref).
 * Pipeline per channel (float64): lanczos3 init → 4× guarded IBP passes
 * (bilinear residual upsample, clamp to [minLR,maxLR], exact box projection).
 * Product v1 processes gamma bytes per channel; linear-light path is future
 * work (constants already mirror research in color.cpp).
 * The engine keeps no mutable global state: the last-residual slot is
 * thread-local, so concurrent renders on separate threads are independent
 * (each worker calls its own thread's functions).
 */

#define VICE_ABI_VERSION 12u /* v12: adds vice_run request entry + capabilities */
/* Experiment hook: normal builds run four IBP passes. Variant builds (the
 * fundamentals audit) override this with -DVICE_ITERS=n; the default is
 * unchanged, so shipped output is bit-identical. */
#ifndef VICE_ITERS
#define VICE_ITERS 4
#endif

/* Capability bits returned by vice_capabilities(). */
#define VICE_CAP_SCALE_2 (1u << 0)
#define VICE_CAP_SCALE_3 (1u << 1)
#define VICE_CAP_SCALE_4 (1u << 2)
#define VICE_CAP_SCALE_8 (1u << 3)
#define VICE_CAP_NOISY (1u << 4)
#define VICE_CAP_PSF (1u << 5)
#define VICE_CAP_DEPTH16 (1u << 6)
#define VICE_CAP_TILED (1u << 7)
#define VICE_CAP_STAGED (1u << 8)
#define VICE_CAP_BURST (1u << 9)

typedef enum vice_mode {
  VICE_MODE_EXACT = 0,
  VICE_MODE_NOISY = 1,
  VICE_MODE_PSF = 2
} vice_mode;

/* Request flags: hints that select the entry inside the engine. */
#define VICE_REQ_TILED (1u << 0)
#define VICE_REQ_STAGED (1u << 1)
#define VICE_REQ_BURST (1u << 2)
#define VICE_REQ_DEPTH16 (1u << 3)

/* One request record instead of one C entry per feature combination.
 *
 * in/out: 8- or 16-bit planes, interleaved (ch = 1, 3, 4), unless BURST is set
 *         (then in is a const u8* const* table of `frames` planes and shifts is
 *         2*frames doubles or NULL for internal registration).
 * mode:   VICE_MODE_EXACT pins every block sum (the product guarantee);
 *         VICE_MODE_NOISY waives it with a soft threshold; VICE_MODE_PSF
 *         declares a Gaussian lens blur and also waives exact sums.
 * flags:  TILED selects the ranged (caller clamp range) shape, STAGED selects
 *         progressive staging, DEPTH16 selects 16-bit samples.
 * Unused fields are ignored; mode-specific parameters must be finite.
 * PSF: iters <= 0 selects 16, eta2 <= 0 selects 0.10.
 */
typedef struct vice_request {
  const void* in;
  void* out;
  int w;
  int h;
  int ch;
  int scale;
  unsigned flags;
  vice_mode mode;
  int frames;          /* burst only: >= 1 */
  const double* shifts;/* burst only: 2*frames doubles, or NULL */
  const double* clamp_lo_hi;
  double eps;
  double shot_a;
  double shot_b;
  double shot_k;
  double sigma;
  int iters;
  double eta2;
} vice_request;

typedef struct vice_result {
  int status;          /* 0 success, -1 rejected */
  double residual;     /* last forward residual in levels, or -1 */
  unsigned applied;    /* mode + effective flags actually used */
} vice_result;

/* Unified entry: validates once, dispatches to the matching implementation.
 * Additive: the per-feature entries below remain available and unchanged. */
vice_result vice_run(const vice_request* request);
unsigned vice_capabilities(void);

unsigned vice_abi_version(void);

/* Upscale w×h×ch bytes (ch = 1, 3, or 4) by scale (2, 3, 4) into out
 * (caller allocates w*scale*h*scale*ch bytes). Returns 0 on success,
 * -1 on bad arguments. Output is rounded to bytes (product path).
 * Scale 4 runs hierarchical 2→4 staging internally (Stage-4 adoption). */
int vice_upscale(const unsigned char* in, int w, int h, int ch, int scale, unsigned char* out);

/* Tiled-reconstruction entry: same contract as vice_upscale (scales 2, 3, 4)
 * except the per-channel clamp range is caller-supplied (2×ch doubles:
 * lo,hi per channel) instead of tile-local — keeps tiled runs consistent
 * with whole-image runs. The exported name keeps the historical `ranged`
 * spelling because the ABI is frozen; in product language this is the tiled
 * entry. clamp_lo_hi entries must be finite, ordered
 * (lo ≤ hi) and inside the entry's sample domain: 0..255 for this 8-bit
 * entry, 0..65535 for vice_upscale_ranged_u16. NaN/inf, an inverted range or a
 * value outside that domain returns -1 (it is a caller bug, not a clamp to
 * honour). Used by the web worker for large inputs. */
int vice_upscale_ranged(const unsigned char* in, int w, int h, int ch, int scale,
                        unsigned char* out, const double* clamp_lo_hi);

/* Burst fusion (Stage 5): n frames (all w×h×ch) with subpixel displacements
 * reconstruct jointly at scale (2 or 4). shifts is 2×n LR-pixel doubles or
 * NULL to estimate + gate internally (confidence, aliasing trap, prediction
 * gate; <2 kept falls back to single-frame on frame 0). Frame 0 is the
 * reference for projection and quantization. Same return contract. */
int vice_upscale_burst(const unsigned char* const* in, int n, int w, int h, int ch, int scale,
                       unsigned char* out, const double* shifts_or_null);

/* shifts_or_null entries must all be finite (any NaN or ±inf returns -1;
 * no partial reconstruction is started). */

/* Hierarchical progressive upscale by scale (2, 4, 8): float64 staging
 * through 2x steps, every stage projecting against the input; integer-exact
 * block quantization applies once at the final scale. Same return contract. */
int vice_upscale_progressive(const unsigned char* in, int w, int h, int ch, int scale,
                             unsigned char* out);

/* ABI v11: tiled progressive entry (scales 2, 4, 8). Same contract as
 * vice_upscale_progressive except clamp_lo_hi supplies the GLOBAL per-channel
 * 0..255 range so tiles reproduce the whole-image result bit-exactly. */
int vice_upscale_ranged_progressive(const unsigned char* in, int w, int h, int ch, int scale,
                                    unsigned char* out, const double* clamp_lo_hi);

/* ABI v6: 16-bit reconstruction. Same contract as vice_upscale (ch = 1, 3 or 4;
 * scales 2, 3, 4, 8 — 4 and 8 staged) but samples are unsigned 16-bit, 0..65535,
 * and the exact block-sum guarantee is enforced at 16-bit granularity: every
 * s×s output block sums to exactly s² × the source sample.
 *
 * The reconstruction itself runs in 0..255 level units (sample/257, exact since
 * 65535 = 255×257), so eta2 and the descriptor thresholds keep their calibrated
 * meaning and a u16 image whose samples are all k×257 reproduces the 8-bit
 * result scaled by k, with exact s²×257k block sums. (Per-sample values differ
 * by at most one 8-bit level — 257 u16 units — because the output quantiser
 * works on the finer grid; it is not bit-identical.) Precision above 8 bits is
 * therefore carried by the quantiser and the target, not by re-tuning the
 * engine. Neighbourhoods carrying sub-level (non-k×257) samples keep detail
 * gain >=1 so fine structure is not shrunk toward the block mean, while pure
 * k×257 content follows the 8-bit detail law exactly. */
int vice_upscale_u16(const uint16_t* in, int w, int h, int ch, int scale, uint16_t* out);

/* ABI v7: tiled 16-bit reconstruction. Same contract as vice_upscale_ranged
 * (scales 2, 3, 4; the per-channel clamp range is supplied by the caller so
 * tiles stitch exactly), with 16-bit samples and 16-bit exact sums. The clamp
 * range is in 16-bit sample units (0..65535), not the engine's internal levels. */
int vice_upscale_ranged_u16(const uint16_t* in, int w, int h, int ch, int scale,
                            uint16_t* out, const double* clamp_lo_hi);

/* ABI v8: noise tolerance, OPT-IN and NOT covered by the range guarantee.
 *
 * The default entries pin every block mean to the observation, which bakes
 * sensor noise into the output. These relax the data term to |DHx - y| <= eps
 * instead (soft-thresholded before back-projection, no projection after), so
 * block sums are deliberately NOT exact and the result does not downscale back
 * to the input. eps is the declared noise level in the buffer's own sample units
 * (0..255 or 0..65535); pass 0 to reduce to plain (unprojected) back-projection.
 *
 * Measured on the Kodak corpus with synthetic noise (see tools/eval/check-noise.mjs,
 * 24 images at 2x): +0.29 dB at sigma 8 uniform noise and +0.22 dB under the
 * shot-noise regime (sigma ~3 dark to ~10.5 highlight), against a clean-input
 * change of ~+0.03 dB (no measurable cost). eps is NOT estimated in-engine —
 * it must come from the caller (the studio derives it from EXIF ISO). Scales
 * 2, 3, 4, 8 (4 and 8 staged). */
int vice_upscale_noisy(const uint8_t* in, int w, int h, int ch, int scale,
                       uint8_t* out, double eps);
int vice_upscale_noisy_u16(const uint16_t* in, int w, int h, int ch, int scale,
                           uint16_t* out, double eps);

/* ABI v10: tiled noise tolerance. Same waiver as vice_upscale_noisy, with the
 * ranged contract: clamp_lo_hi is the GLOBAL per-channel range (2 x ch doubles,
 * byte units) so tiles reconstruct exactly as they would whole-image. Scales
 * 2, 3, 4.
 *
 * shot_a/shot_b/shot_k select the signal-dependent threshold instead of the
 * scalar eps: eps(y) = k*sqrt(a*y + b) per sample (y in 0..255 levels), the
 * shape real sensor noise has, since shot noise grows with signal. Pass k = 0
 * for the scalar form. The scalar case is exactly what a = 0, b = (eps/k)^2
 * produced through the old standalone shot entry, so folding the two removed a
 * duplicate path without losing a mode.
 *
 * This used to be two entries (vice_upscale_noisy_shot for whole-image, this
 * one for tiles); neither the studio nor any gate ever called the shot one, so
 * a whole-image-only shot mode was unreachable while its tiled form did not
 * exist. One entry, both shapes, both covered. */
int vice_upscale_ranged_noisy(const uint8_t* in, int w, int h, int ch, int scale,
                              uint8_t* out, double eps, const double* clamp_lo_hi,
                              double shot_a, double shot_b, double shot_k);

/* RMS forward residual ‖DHx−y‖ of the last successful vice_upscale* call on
 * this thread, in levels (shared by the 8-bit and 16-bit paths). The slot is
 * thread-local; failed calls return -1 and leave it unchanged. */
/* Optional extension: PSF-aware reconstruction (H11). Present when the build
 * exports it. Declares a Gaussian lens blur before box sampling, so it does
 * NOT honour the exact block-sum guarantee and must be labelled accordingly.
 * sigma is in LR pixels; callers must declare it (it cannot be inferred from
 * the residual). Bounds: sigma in [0, 4] LR px and iters in [0, 256], because
 * blur cost is linear in sigma; anything outside returns -1. The residual slot
 * behind vice_psf_last_residual is per-thread, like vice_last_residual. */
int vice_upscale_psf(const unsigned char* in, int w, int h, int ch, int scale,
                     unsigned char* out, double sigma, int iters, double eta2);
double vice_psf_last_residual(void);

double vice_last_residual(void);

#ifdef __cplusplus
}
#endif
