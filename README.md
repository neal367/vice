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
node tools/eval/bench-photos.mjs --baselines
```

| Scale | **Vice** | Lanczos-3 | Bicubic | Mitchell |
|---|---:|---:|---:|---:|
| 2× | **29.36 dB** | 29.08 | 29.02 | 28.98 |
| 4× | **25.55 dB** | 25.29 | 25.31 | 25.30 |

The gain over the best fixed kernel is **+0.28 dB at 2× and +0.26 dB at 4×**.
That is the honest state of the current detail prior: the IBP loop adds ~0.2 dB
over its initializer, and the null-space detail calibration adds the rest.

### Model sensitivity

Same engine, same corpus, different LR degradation:

| LR degradation | Vice | Lanczos-3 |
|---|---:|---:|
| box | 29.36 | 29.08 (+0.28) |
| bicubic | 29.35 | — |
| Gaussian blur 0.6 + box | 26.56 | 26.54 (+0.02) |

Under a realistic optical blur, the whole reconstruction loop is
nearly indistinguishable from its initializer (+0.02 dB). The box contract is a
guarantee, not a general camera model. Reproduce the blur row with
`node tools/eval/bench-photos.mjs --degrade blur:0.6 --scales 2` (gated by
`photo-baselines.blur06.json`).

### Error budget

On 2× box LR (6 images), **99.91%** of the engine's squared error is *inside*
the 2×2 output blocks; only **0.09%** is block-mean error (0.5-level rounding).
The data term is solved. Every remaining dB is a detail-prediction problem.

### What the audit says

- IBP iterations add **+0.18 dB** from 0→4 and **+0.02 dB** from 4→8: converged.
- The null-space detail calibration adds **+0.10 dB at 2× and +0.06 dB at 4×**
  over the loop, and every one of the 48 box cases improved. Blur sensitivity
  stays neutral (+0.01 dB mean, ringing slightly lower).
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
  bounded to that neighborhood's LR range, relaxed up to 20 levels on coherent
  edges. Low-variance areas shrink ringing/extraneous detail; textured areas
  keep or expand it. The step is deterministic, local (3×3 LR support) so tiled
  runs stay bit-exact, and the exact quantizer restores every block sum.

- **Scales 2×/3×** run single-stage. **4× stages 2→4**; **8× chains 2→4→8**,
  each stage projecting against the original observation.
- **16-bit I/O (ABI v6).** `vice_upscale_u16` takes and returns unsigned 16-bit
  samples and enforces exact block sums at 16-bit granularity. The engine works
  in 0–255 level units (`sample / 257`, exact since 65535 = 255 × 257), so no
  constant is re-tuned. A 16-bit synthetic carrying 0.7-level detail measures
  **61.65 dB** on the 16-bit path vs **55.19 dB** on the 8-bit path
  (`node tools/eval/check-16bit.mjs`, scales 2/3/4/8). The studio decodes 16-bit
  PNGs at full depth, badges the result **16-bit**, and downloads it as a 16-bit
  PNG. WebP/JPEG stay 8-bit; neither format has a 16-bit form.
- **Noise tolerance (opt-in, ABI v8/v10).** Pinning block means also pins sensor
  noise, so the noisy entry relaxes the data term to `|DHx−y| ≤ ε`. On the Kodak
  corpus at 2×: **+0.22 dB** at σ 8 uniform noise, **+0.15 dB** under the
  shot-noise regime, **−0.07 dB** at ε=0 (inside the 0.10 dB cost bound), and
  **−0.29 dB** when the level is over-declared. The studio arms it only from
  EXIF ISO and never auto-arms it; large frames use the tiled noisy entry and stitch
  bit-exactly. Results carry a **sums waived** badge.
- **Softness correction (opt-in, PSF path).** For a declared lens blur, the
  engine reconstructs against a Gaussian PSF instead of a box (+0.27 dB at
  σ=0.45 LR px). It costs ~6× more time, is capped at ≤512 px, and is never
  auto-armed. Sums are explicitly waived.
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
node tools/eval/bench-photos.mjs         # PSNR/edge/ringing/SSIM gate
cd web && bun run lint                   # ESLint + tsc --noEmit
cd web && bun run e2e                    # build first; 30 browser tests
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
