# Vice — deterministic image reconstruction

Vice enlarges images with mathematics, not models. No neural nets, no training
data, no hallucination. On the default path every output block averages back to
its source pixel; the same bytes in produce the same bytes out within a build;
and the whole studio runs on your device: a C++/WASM core behind an offline
Next.js PWA.

It is deliberately **not** a competitor to AI upscalers on PSNR. It is a
deterministic reconstruction engine for images whose pixels you can audit.

| Property | Value |
|---|---|
| Scales | 2×, 3×, 4×, 8× |
| Input | browser-decodable images; 16-bit PNG at full depth |
| Runtime | browser WASM, no server, no telemetry |
| Guarantee | every output block sums exactly to its source (default path) |
| Determinism | same input + build ⇒ same bytes |
| Memory | 768 MB ceiling, tiled for large inputs |
| Export | PNG, WebP, AVIF, JPEG (alpha flattening) |

## What it guarantees

- **Range guarantee.** Each `s×s` output block averages to exactly its source
  sample (8-bit and 16-bit) on the default path. Downscale any result with any
  ordinary tool and you recover the input, pixel for pixel. The opt-in noise
  and softness modes deliberately waive this and label the result **sums
  waived**.
- **Residual guarantee.** The loop projects against the observation every pass;
  final forward residuals sit at ~1e-14.
- **Determinism.** Same bytes in, same bytes out within a build. Native vs WASM
  parity is held to ≤1 level / ≥55 dB (`tools/wasm/parity.mjs`); compilers
  reassociate float sums, so cross-runtime parity is an envelope, not bytes.
- **Tiled = whole.** Large inputs split into overlapping halo tiles; tiles
  stitch bit-exactly against a whole-image run at 2×/3×/4×
  (`tools/wasm/tiling-check.mjs`). 8× uses the tiled progressive entry.
- **Local.** 100% browser-local, offline after first load, zero telemetry, zero
  server dependencies.

## Measured results

Protocol: 24-image Kodak corpus, box downsampling (the model the exact-sum
guarantee describes), engine vs fixed kernels through the same integer-exact
quantiser. Higher is better.

```sh
node tools/eval/bench-photos.mjs --scales 2,4 --baselines
```

| Scale | **Vice** | Lanczos-3 | Bicubic | Mitchell |
|---|---:|---:|---:|---:|
| 2× | **29.90 dB** | 29.60 | 29.50 | 29.44 |
| 4× | **25.88 dB** | 25.56 | 25.55 | 25.52 |

The same refreshed baseline includes 3× (`27.51 dB`, ringing `0.099`) and
**8×** (`23.58 dB`, ringing `1.465 levels/px`); `bun run bench:photos:8x` gates
it. A coherence-weighted tangent-smoothing post-pass now adds **+0.068 dB at
4×** and **+0.055 dB at 8×** on Kodak, with held-out Set5/Set14 gains at both
scales and lower ringing. Scale-specific scalar strengths, extra passes,
kernel footprints, inside-block frequency damping, nonlocal detail averaging
and directional 4×→8× initialisers were neutral or worse.

The gain over the best fixed kernel is **+0.30 dB at 2× and +0.32 dB at 4×**.
That is the honest state of the current detail prior: the IBP loop adds ~0.2 dB
over its initializer, and the null-space detail calibration adds the rest.
The figures above are from the documented r0k.us Kodak files; the previous
table had two stale rows (`kodim04`, `kodim23`) that did not match that
download, so absolute means shifted when the baselines were refreshed.

### Held-out checks

Kodak alone can hide overfitting. The standard Set5/Set14 sets use the same box
protocol and are gated with tracked baselines (`bun run bench:photos:sets`;
fetch first with `bun run fetch:sets`):

| Corpus | Images | Mean PSNR (2×/3×/4×) | 8× PSNR | Ringing (2×/3×/4×) |
|---|---:|---:|---:|---:|
| Set5 | 5 | 31.05 dB | 23.94 dB | 0.133 |
| Set14 | 14 | 27.51 dB | 22.21 dB | 0.137 |

`bun run bench:photos:sets:8x` gates the 8× held-out cases against the same
files; the 8× gain over the old prior holds on both held-out sets.

Corpora are verified against tracked/fetched manifests (byte count + SHA-256)
before measuring: Kodak against `tools/eval/manifests/kodak.json`, downloaded
sets against their `manifest.json`. `bun run check:corpus` checks any present
dataset; stale files fail loudly instead of looking like an engine regression.

### Model sensitivity

Same engine, same corpus, different LR degradation:

| LR degradation | Vice | Lanczos-3 |
|---|---:|---:|
| box | 29.90 | 29.60 (+0.30) |
| bicubic | 29.87 | — |
| Gaussian blur 0.6 + box | 26.91 | 26.90 (+0.01) |

Under a realistic optical blur, the whole reconstruction loop is
nearly indistinguishable from its initializer (+0.01 dB). The box contract is a
guarantee, not a general camera model. Reproduce the blur row with
`node tools/eval/bench-photos.mjs --degrade blur:0.6 --scales 2` (gated by
`photo-baselines.blur06.json`).

### Error budget

On 2× box LR (6 images), **99.91%** of the engine's squared error is *inside*
the 2×2 output blocks; only **0.09%** is block-mean error (0.5-level rounding).
The data term is solved. Every remaining dB is a detail-prediction problem.

### What the audit says

- IBP iterations add **+0.18 dB** from 0→4 and **+0.02 dB** from 4→8: converged.
- The null-space detail calibration and tightened local-range guard add
  ~0.12 dB at 2× and ~0.07 dB at 4× over the loop, with lower ringing; blur
  sensitivity stays neutral (+0.01 dB mean, worst case within 0.02 dB).
- With the edge penalty disabled, 4 iterations are slightly *worse* than the
  Lanczos initializer. The gain comes from the prior, not the loop.
- Per-image oracle over every init/iteration/eta variant adds **+0.03 dB** over
  the default: configuration tuning is exhausted.
- A per-block oracle over four priors (Lanczos, bicubic, Kaiser, engine) finds
  **+0.34 dB** of headroom on 6 images — but it needs a real content-adaptive
  selector, and it is still selecting among weak priors.

The next lever is a stronger predictive null-space prior and a calibrated
degradation model, not more iterations.

## How it works

Per channel, in float64:

```
Lanczos-3 init
  → 4 guarded IBP passes
      (bilinear residual upsample, edge-overshoot penalty,
       clamp to the observed range, exact box projection)
  → local-variance detail calibration (range-guarded)
  → integer-exact block quantization
```

- **Null-space detail calibration.** After IBP, each `s×s` block's deviation
  from its source sample is scaled by a local-variance gain (about 0.91 in flat
  LR up to 1.48 in strong texture, computed over the 3×3 LR neighborhood) and
  bounded tightly to that neighborhood's LR range. The old 20-level
  coherent-edge allowance let halo re-enter after the loop; removing it
  improves mean PSNR and cuts ringing (~8%) at both 2× and 4×. Low-variance
  areas shrink ringing/extraneous detail; textured areas keep or expand it.
  The step is deterministic, local (3×3 LR support) so tiled runs stay
  bit-exact, and the exact quantizer restores every block sum.

- **Scales 2×/3×** run single-stage. **4× stages 2→4**; **8× chains 2→4→8**,
  each stage projecting against the original observation.
- **4×/8× tangent smoothing (8- and 16-bit paths).** After the exact quantizer,
  a two-pass coherence-weighted average along the LR structure-tensor tangent
  re-pins each block through the same quantizer. At 4× it adds **+0.068 dB** on
  24 Kodak images, **+0.197 dB** on Set5 and **+0.107 dB** on Set14; at 8×,
  **+0.055 / +0.163 / +0.086 dB**. Edge PSNR and SSIM rise, ringing falls,
  exact block sums stay exact at both sample depths, and the worst gated image
  is −0.010 dB.
- **16-bit I/O (ABI v6).** `vice_upscale_u16` takes and returns unsigned 16-bit
  samples and enforces exact block sums at 16-bit granularity. The engine works
  in 0–255 level units (`sample / 257`, exact since 65535 = 255 × 257), so no
  constant is re-tuned. A 16-bit synthetic carrying 0.7-level detail measures
  **63.34 dB** on the 16-bit path vs **55.19 dB** on the 8-bit path
  (`node tools/eval/check-16bit.mjs`, scales 2/3/4/8; every scale beats the
  8-bit path, +8.15 dB at 2×). Neighbourhoods containing sub-level samples keep
  detail gain ≥1 instead of shrinking fine detail toward the block mean. The
  4×/8× tangent post-pass runs in 16-bit sample units and keeps exact 16-bit
  block sums (16-bit 4× gate gain now +2.85 dB over the 8-bit path). The
  studio decodes 16-bit PNGs at full depth, badges the result **16-bit**, and
  downloads it as a 16-bit PNG. WebP/JPEG stay 8-bit; neither format has a
  16-bit form.
- **Noise tolerance (opt-in, ABI v8/v10).** Pinning block means also pins sensor
  noise, so the noisy entry relaxes the data term to `|DHx−y| ≤ ε`. On the Kodak
  corpus at 2×: **+0.23 dB** at σ 8 uniform noise, **+0.16 dB** under the
  shot-noise regime, **−0.08 dB** at ε=0 (inside the 0.10 dB cost bound), and
  **−0.31 dB** when the level is over-declared. The studio arms it only from
  EXIF ISO through calibrated `k = 0.20` (12 real camera JPEGs, ISO 200–12800;
  `tools/eval/manifests/iso-calibration.json`) and never auto-arms it; large
  frames use the tiled noisy entry and stitch bit-exactly. Results carry a
  **sums waived** badge.
- **Softness correction (opt-in, PSF path).** For a declared lens blur, the
  engine reconstructs against a Gaussian PSF instead of a box: **+1.14 dB** at
  σ=0.45 LR px / 16 passes on 24 Kodak images, with ±0.15 sigma mis-declaration
  still +0.63/+0.88 dB and every image improving by ≥0.76 dB (held-out
  Set5/Set14 at 2×/3×/4×: mean +0.73 to +1.65 dB, worst image +0.32 dB). The
  PSF path uses a smaller edge-overshoot penalty than the box path (`eta2` 0.10
  vs 0.50): its forward model already constrains edges, so 0.50 biased the
  deconvolution; 0.10 keeps nearly all of `eta2=0`'s gain without the 2×
  ringing increase. It costs ~3–4× more time at 2× (~3× at 4×), is capped at
  ≤512 px in the studio, and is never auto-armed. Sums are explicitly waived.
  16 passes gives +1.141 dB vs +1.180 dB at 24 passes (+0.039 dB for ~1.4×
  cost), so 16 stays the default; the Gaussian blur now runs row-major with
  f64x2 columns (bit-identical output), down from ~5×/6.5×.
  At 4× the gain is smaller (+0.49 dB, sigma ±0.15 +0.29/+0.31 dB) and still
  positive on both sides. At 8× the fit runs through the 2→4 stages and one
  bicubic 2× interpolation: **+0.31 dB** oracle gain on 24 Kodak images,
  sigma ±0.15 **+0.19/+0.15 dB**, worst image +0.15 dB, and cheaper than the
  8× exact path. The studio offers PSF at 2×–8× within the existing input and
  memory caps.
- **Burst fusion.** Multi-frame sub-pixel registration with confidence gating,
  up to 8 low-light/burst captures.
- **JPEG/block awareness (H10)** is implemented and gated but retired from the
  product path: the measured effect was within ±0.02 dB even on the blocky case
  it targets. `kDeblockEta3` re-enables it for experiments.

## Performance and memory

- **WASM SIMD (f64x2)** on the vertical sampler and the regularization update,
  plus row-invariant geometry hoisted out of the regularization-map expansion.
  Both keep the scalar expression order, so output is bit-identical
  (characterization 12/12); measured **15–25% faster** at 2×/4×.
- **Zero-allocation IBP inner loop**, precomputed upsample plans, and an instant
  bypass for constant/alpha channels (25% less work on RGBA, 100% on flat tiles).
- **Measured memory ceiling:** a 768 MB cap, fitted to WASM heap growth
  (≈2.5 / 5.7 / 8.7 / 9.1 planes per HR pixel at 2/3/4/8×; the admission model
  rounds to 4 / 8 / 9.5 / 10). 512² at 8× needs ~1.3 GB whether RGBA or
  grayscale. A whole-image 8× run is capped at 384 px; larger inputs use 256 px
  halo tiles, one lane under the cap. `tools/wasm/mem-check.mjs` re-measures the
  model and fails if it under-counts.
- **Parallel tiling** across a Web Worker pool (up to 8 cores) with per-tile
  progress and job cancellation.

## The studio

- **Input:** drag & drop single images or bursts, browse, or paste (`Ctrl+V`).
- **Verify, on your own result:** the result reports its guarantee
  automatically: `exact · N blocks`, or `N/M off · max X` on the paths that
  waive block sums.
- **Compare:** split/diff view, zoom and pan with high-DPI canvas rendering.
- **Batch:** sequential multi-file upscale with a bottom result strip and
  per-file download.
- **Export:** PNG, WebP (~70% smaller), AVIF, JPEG (alpha compositing), with a
  quality control for lossy formats. The filename reflects the bytes the
  browser actually produced, so an unsupported encoder degrades to PNG honestly.
- **PWA:** offline after first load, installable, no telemetry.

## Quick start

```sh
cd web
bun install
bun run dev          # http://localhost:3000
bun run build        # production build + service-worker precache
```

The committed WASM build lives in `web/public/wasm`; there is no emsdk on the
deploy target. If you change `core/`, rebuild and commit both artifacts:

```sh
powershell -File core/wasm-build.ps1   # or bash core/wasm-build.sh
node tools/wasm/parity.mjs             # fails if the binary no longer matches core/src
```

## Verify

```sh
bun run test                             # golden exact-sum gate (fresh clone)
bun run test:ref                         # TS reference suite (needs local research/)
cmake -S core -B core/build -G "Visual Studio 18 2026" -A x64  # or your VS generator
cmake --build core/build --config Release
./core/build/Release/vice_tests.exe      # native gates, ALL PASS
node tools/wasm/smoke.mjs                # ABI + residual + exact block sums
node tools/wasm/parity.mjs               # committed WASM vs native core
node tools/wasm/tiling-check.mjs         # tiled vs whole (bit-exact)
node tools/wasm/mem-check.mjs            # measured heap vs the memory model
node tools/wasm/characterize.mjs         # 12 ABI paths, byte-identical baseline
node tools/wasm/bench.mjs                # informational: 2×/4×/8× wall time
node tools/eval/bench-photos.mjs         # photo gate: 2×/3×/4× luma+RGB+chroma+ΔE2000
node tools/eval/bench-photos.mjs --scales 8  # 8× photo fidelity gate
bun run check:corpus                     # verify downloaded corpora (bytes + SHA-256)
bun run fetch:sets && bun run bench:photos:sets  # optional held-out Set5/Set14 gate
node tools/eval/check-16bit.mjs          # 16-bit fine-detail gate (2×/3×/4×/8×)
node tools/eval/check-psf.mjs            # opt-in PSF oracle + sigma sensitivity
node tools/eval/check-noise.mjs          # opt-in noise path + ISO mapping
bun run check:perf                       # local perf guard: PSF/default cost ratio
cd web && bun run lint                   # ESLint + tsc --noEmit
cd web && bun run e2e                    # build first; 31 browser tests
```

## Layout

```
vice/
├─ research/          # local-only math program: reference TS, battery, verdicts
├─ core/              # C++20 engine (ABI 12)
│  ├─ include/vice.h            # C ABI: upscale, tiled, progressive, burst, noisy, PSF
│  ├─ src/                      # kernels, forward, descriptors, burst,
│  │                            # regularization, detail, ibp, progressive, color, api
│  ├─ tests/test_all.cpp        # native gates incl. tile bit-exactness & burst
│  ├─ apps/vice_upscale.cpp     # PPM CLI (validation bridge)
│  └─ wasm-build.sh / .ps1      # em++ build scripts
├─ tools/wasm/        # entry, smoke/parity/tiling/memory/characterization, bench
├─ tools/eval/        # photo benchmark, 16-bit/noise/burst/PSF checks
│  └─ data/           # gitignored datasets (Kodak, Set5/14, BSD100, Urban100)
└─ web/               # Next.js 16.5 + React 19.3 studio (bun, Turbopack)
   ├─ domain/         # shared vocabulary: image/job types, policy, typed errors
   ├─ engine/         # plan/execute facade, tiling, memory model, worker protocol
   ├─ application/    # workspace session: job lifecycle, options, batch, errors
   ├─ platform/       # decode/export adapters: canvas, 16-bit PNG, encoders
   ├─ features/       # React studio: workspace, viewport, controls, dropzone
   └─ lib/            # codecs and pure helpers: PNG, EXIF, 16-bit samples, verify
```

## Scope and current status

Vice currently solves one inverse problem very well: **exact reconstruction of
box-averaged images**, with deterministic, auditable output. On that contract
it is near its ceiling (the loop plus detail calibration add ~0.3 dB over the
initializer at 2×, ~0.2 dB of it from the loop). It is not yet a general photo
upscaler: under a realistic optical blur its advantage over Lanczos collapses,
because the degradation model is a special case and the detail prior is still
shallow.

Two honest paths forward:

1. **Own the niche** — the best deterministic, training-free, exact block-sum
   reconstructor for box-averaged data.
2. **Build the photo foundation** — a calibrated PSF/noise model and a
   predictive null-space prior (structure tensor, directional interpolation,
   scale-corrected self-similarity, fixed sparse bases), with the box contract
   kept as a mode.

Until one of those lands, treat the PSNR tables above as the claim: **best
against fixed interpolation on the exact-sum box model**, not against AI.
