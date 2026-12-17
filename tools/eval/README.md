# Vice Golden-Image Regression Corpus

Deterministic PSNR regression tests for the Vice WASM upscaler.
All images are generated synthetically in JS — no external image file dependencies.

## What It Does

`run-golden.mjs` generates six small (≤ 32 px) grayscale test patterns,
upscales them through the Vice WASM binary, then computes **PSNR** by
box-downsampling the output back to the original resolution and comparing
it against the input. Results are compared to stored baselines; the runner
fails (`exit 1`) if any case regresses more than **0.1 dB**.

### Test Cases

| ID | Input | Size | Scale | Pattern |
|----|-------|------|-------|---------|
| `step-2x` | 32×32 | 1ch | 2× | Step edge (left=0, right=255) |
| `gradient-2x` | 32×32 | 1ch | 2× | Horizontal linear ramp (x×8, clamped) |
| `flat-2x` | 32×32 | 1ch | 2× | Uniform gray (128) |
| `step-4x` | 16×16 | 1ch | 4× | Step edge (left=0, right=255) |
| `gradient-4x` | 16×16 | 1ch | 4× | Horizontal linear ramp |
| `checkerboard-2x` | 32×32 | 1ch | 2× | Alternating 0/255 per pixel |

### PSNR Method

```
PSNR = 10 × log₁₀(255² / MSE)
MSE  = mean squared error between
       box-downsampled(upscaled output) and original input
```

The Vice engine conserves block sums exactly (integer-exact), so all
synthetic test cases currently yield **Infinity dB** (MSE = 0). The runner
treats Infinity as a passing condition and guards against regressions that
would drop below a finite value.

## Running

```sh
# Regression check (uses baselines.json):
node tools/eval/run-golden.mjs

# Regenerate baselines from current WASM output:
node tools/eval/run-golden.mjs --update
```

### Output Examples

```
PASS step-2x psnr=Infinity
PASS gradient-2x psnr=Infinity
PASS flat-2x psnr=Infinity
PASS step-4x psnr=Infinity
PASS gradient-4x psnr=Infinity
PASS checkerboard-2x psnr=Infinity
```

Failure output:

```
FAIL gradient-2x psnr=34.10 (baseline=34.25, delta=-0.15)
```

Exit code is `0` (all pass) or `1` (any failure).

## Updating Baselines

Run `--update` after intentional algorithmic changes that alter output:

```sh
node tools/eval/run-golden.mjs --update
git add tools/eval/baselines.json
git commit -m "chore: update golden baselines for <reason>"
```

`photo-baselines.json` stores metrics, not corpus hashes: if a re-download
replaces a Kodak file, the stored numbers stop being directly comparable. Treat
a corpus change as a deliberate re-baseline (`--update`) and record why. A
non-box degradation gets its own file instead (`photo-baselines.<tag>.json`,
e.g. `photo-baselines.blur06.json`), so adding blur cases never makes a box
gate report `MISSING` cases.

## Native throughput probe

`bench-native.mjs` times the release CLI instead of the WASM entry, so compiler
and build-flag changes can be compared without a browser. It generates the same
deterministic photo-like input for every run and reports the median wall time.

```sh
# Default: 1024x1024 RGB, scales 2 and 4, five runs each
node tools/eval/bench-native.mjs

# Compare an alternate build (for example, AVX2 disabled)
VICE_CLI=.scratch/build-noavx/Release/vice_upscale.exe node tools/eval/bench-native.mjs

# Smaller/longer runs
node tools/eval/bench-native.mjs --size 512 --runs 9
```

## Photo fidelity bench

`run-golden.mjs` only proves the exact-sum constraint (every case is
`Infinity`), so it cannot see a change in how the image actually looks.
`bench-photos.mjs` is the fidelity gate: it upscales a real photo corpus and
scores the result against full-resolution truth.

```sh
# Gate: fails if any case drops >0.05 dB PSNR or rings >0.15 levels/px more
node tools/eval/bench-photos.mjs

# Show per-image rows
node tools/eval/bench-photos.mjs --verbose

# Re-baseline after an intentional algorithm change
node tools/eval/bench-photos.mjs --update

# Other scales (default 2,4; 8 needs ~1 GB and a while)
# 3x center-crops images whose dimensions are not divisible by 3, so Kodak
# actually produces cases instead of silently skipping all of them.
node tools/eval/bench-photos.mjs --scales 2,3,4,8 --limit 6

# Candidate engine through the same harness (no gate; write per-case JSON)
node tools/eval/bench-photos.mjs --engine .scratch/probe/out/core.js \
  --scales 2,3,4 --no-gate --json .scratch/probe/results/exp.json

# Realistic LR degradations and extra metrics
node tools/eval/bench-photos.mjs --degrade blur:0.6 --channels rgb --metrics psnr,ssim,de2000
node tools/eval/bench-photos.mjs --degrade yuv420 --channels chroma
node tools/eval/bench-photos.mjs --degrade jpeg:8 --channels rgb   # needs ffmpeg

# Standard report-only sets (download once; gitignored)
node tools/eval/fetch-sets.mjs --sets set5,set14
node tools/eval/bench-photos.mjs --corpus set5,set14 --no-gate

# Score Lanczos-3 / bicubic / Mitchell through the same quantiser (~1 min)
node tools/eval/bench-photos.mjs --baselines
```

`--baselines` answers "is the loop actually worth it?" on the same cases: each
fixed kernel is upsampled with the engine's own edge and weight conventions,
then quantised s×s at a time under the identical exact-sum contract, so the
difference is purely how samples between grid points get chosen. Current
numbers (24 images, 48 cases):

| scale | engine | lanczos3 | bicubic | mitchell |
|---|---|---|---|---|
| 2× | 29.36 | 29.08 (−0.28) | 29.02 (−0.34) | 28.98 (−0.38) |
| 4× | 25.55 | 25.29 (−0.26) | 25.31 (−0.24) | 25.30 (−0.25) |

So the engine buys **+0.28 dB at 2× and +0.26 dB at 4×** over the best fixed
kernel here (the guarded loop contributes ~0.18/0.20 dB; the variance-calibrated
detail prior adds the rest). The margin is real but small, and it is not where
the product's value lives — the guarantees are. Treat these baselines as the
control group for future hypotheses: anything that cannot beat bicubic +
exact sums by a clear margin is not buying quality.

**Method.** LR = s×s box mean of the truth — the operator the engine assumes.
PSNR is measured on luma Y against the truth (fidelity, not consistency).
*Edge* PSNR uses the top-decile gradient mask, fixed by the truth so runs stay
comparable. *Ringing* is the mean overshoot beyond the truth's own 3×3 range in
levels/pixel. The gate fails a case on any of: PSNR drop >0.05 dB, edge-PSNR
drop >0.05 dB, ringing growth >0.15, SSIM drop >0.002, a broken exact-sum
contract, or a forward residual above 1e-9 (normal runs are ~1e-14).

### Degradation sensitivity

The box row is the contract; it is not the only LR a photo engine will meet.
Run the same corpus and baselines under the degradations the harness supports:

```sh
node tools/eval/bench-photos.mjs --degrade box --baselines
node tools/eval/bench-photos.mjs --degrade bicubic --scales 2 --no-gate
node tools/eval/bench-photos.mjs --degrade blur:0.6 --scales 2 --baselines
```

Current 2× numbers (24 Kodak):

| LR | engine | lanczos3 |
|---|---:|---:|
| box | 29.36 | 29.08 (+0.28) |
| bicubic | 29.35 | — |
| Gaussian 0.6 + box | 26.56 | 26.54 (+0.02) |

The blur row is the honest test: the box advantage collapses to **+0.02 dB**.
A change that only moves the box row is optimizing the contract, not the photo
model. The blur run is gated by `photo-baselines.blur06.json`; re-baseline it
with `--degrade blur:0.6 --scales 2 --update` after an intentional change.

**Extended measurement (report-only).** The same harness also supports:

- `--channels rgb|chroma|all` — RGB and Cb/Cr PSNR, because every shipped
  baseline is luma-only.
- `--metrics ms-ssim,banding,de2000` — MS-SSIM, a deterministic banding proxy
  (second-difference energy in the flattest half of the truth), and CIEDE2000.
- `--degrade bicubic|blur:SIGMA|yuv420|jpeg:Q` — anti-aliased bicubic LR,
  linear-light Gaussian blur (SIGMA in LR pixels) before box sampling, 4:2:0
  chroma subsampling, and an optional ffmpeg JPEG round-trip (`Q` is ffmpeg
  `q:v` 2..31; skipped/failed loudly when ffmpeg is absent).
- `--corpus kodak,set5,set14,bsd100,urban100` and `fetch-sets.mjs` — Kodak is
  the gate; the standard sets are report-only until deliberately promoted, and
  live under the gitignored `data/sets/`.
- `--engine CORE.js`, `--json PATH`, `--perf` — candidate runs and per-case
  ms/heap measurement.
- Scales that do not divide an image (3× on 768×512) are measured on a
  deterministic center crop, so a scale cannot silently check zero cases.

New metrics are **report-only**: `--update` stores whatever was computed, so do
not run it during an experiment. Compare the candidate's per-case JSON against
the unchanged shipped baseline.

**Experiment protocol.** Pre-register the hypothesis (`.scratch/probe/experiments.json`),
build the candidate behind a `VICE_EXPERIMENT_*` define with a separate
`core.js`, and run shipped and candidate on the same corpus. Strict fidelity
acceptance: mean PSNR ≥ baseline + 0.05 dB, edge PSNR ≥ baseline, ringing ≤
baseline + 0.02, SSIM/MS-SSIM ≥ baseline, no image more than 0.02 dB below its
baseline, exact sums and residual unchanged. Opt-in modes must be off by
default, never auto-armed, and badged when they waive sums.

```sh
# Build an isolated variant (never touches the committed wasm)
powershell -File tools/eval/build-variant.ps1 -Out .scratch/probe/out/e1-bicubic/core.js -BpKernel Bicubic
powershell -File tools/eval/build-variant.ps1 -Out .scratch/probe/out/e2-lanczos4/core.js -InitKernel Lanczos4
powershell -File tools/eval/build-variant.ps1 -Out .scratch/probe/out/e3-2-6-4/core.js -Stage2 2 -Stage4 6

# Score each against the unchanged shipped baseline
node tools/eval/bench-photos.mjs --engine .scratch/probe/out/e1-bicubic/core.js \
  --scales 2,3,4 --no-gate --json .scratch/probe/results/e1-bicubic.json --perf
```

**Corpus.** 24 Kodak PNGs (~15 MB), gitignored under `tools/eval/data/photos/`:

```sh
# bash
mkdir -p tools/eval/data/photos
for i in $(seq -w 1 24); do
  curl -fsSL -o tools/eval/data/photos/kodim$i.png https://r0k.us/graphics/kodak/kodak/kodim$i.png
done
```

```powershell
# PowerShell
$d = "tools/eval/data/photos"; New-Item -ItemType Directory $d -Force | Out-Null
1..24 | % { Invoke-WebRequest ("https://r0k.us/graphics/kodak/kodak/kodim{0:d2}.png" -f $_) -OutFile (Join-Path $d ("kodim{0:d2}.png" -f $_)) }
```

Reference numbers on the shipped build: mean PSNR **27.452 dB**, edge
**21.456 dB**, ringing **0.165 levels/px** over 48 cases (24 images × 2×,4×,
~12 s). The null-space detail calibration accounts for +0.076 dB of the PSNR
(2× +0.096, 4× +0.055; all 48 box cases improved) and leaves blur sensitivity
neutral (mean +0.010 dB on the blur:0.6 row, worst case −0.034 dB).

## 16-bit gate

```sh
node tools/eval/check-16bit.mjs
```

Reconstructs a synthetic 16-bit image whose fine structure (amplitude 180/65535,
i.e. 0.7 of an 8-bit level) is invisible after 8-bit rounding, then asserts
exact 16-bit block sums, a forward residual under 1e-5, and at least +1 dB over
the 8-bit path at 2× (the fine-structure claim; larger scales are gated on exact
sums and residual). It runs scales 2, 3, 4 and 8 (the whole product surface).
Current numbers at 2×: **61.65 dB** vs **55.19 dB** (+6.47); every scale keeps
exact sums and a residual near 1e-14. It also checks the ABI version, so it
fails loudly if the WASM and the JS layer drift apart.

## Noise gate

```sh
bun tools/eval/check-noise.mjs
```

Holds the claims of the opt-in noise path: the default entry still keeps exact
block sums, enabling the mode with ε=0 changes clean input by <0.10 dB, ε≈σ/2
gains >0.10 dB on σ=8 noisy input (currently +0.22), and the EXIF ISO reader
(little- and big-endian) plus the ISO→ε mapping are sane. It also reports the
deliberate downside — over-declaring ε on a clean image costs 0.29 dB — because
that is the risk the UI has to communicate.

## Noise gate: two noise models

`check-noise.mjs` scores the opt-in noise path under **uniform gaussian** noise
(the easy case) and under **shot noise** (sigma grows with signal, plus a read
floor), which is what real sensors produce. The distinction matters: uniform
noise flatters the mode, and an early version of this gate passed on it alone
while the shot-noise gain was +0.04 dB.

Measured sweep at 2× over 10 corpus images, gain vs the exact-sum path:
the table below is the earlier sweep that established the trend; the gate itself
now runs **24 images** at the σ 3→10.5 regime and reports **+0.153 dB at eps 4**
(+0.123 at eps 2), plus **+0.218 dB** on uniform σ 8.

| shot sigma (dark → highlight) | best eps | gain |
|---|---|---|
| 2.4 → 5.1 | 2 | +0.05 dB |
| 3 → 10 | 4 | +0.25 dB |
| 4.5 → 15 | 8 | +0.48 dB |

So the mode pays only where it is needed — genuinely noisy frames — and the best
eps tracks the noise level rather than sitting at a fixed value. That is the
argument for taking it from EXIF ISO instead of a constant.

### Signal-dependent threshold (ABI v9, folded into v10)

Passing shot_k > 0 to `vice_upscale_ranged_noisy` selects eps(y) = k·sqrt(a·y + b)
instead of one number, matching how shot noise actually varies across a frame;
k = 0 gives the scalar form. Measured against a fixed eps that is *tuned per
scenario* (an oracle — the fair test for the mechanism, not for the product):

| shot sigma | best fixed eps | adaptive k=0.5 |
|---|---|---|
| 3 → 10 | +0.251 dB | +0.260 dB |
| 4.5 → 15 | +0.482 dB | +0.487 dB |

It is marginally better, and clearly better than a fixed eps that was *not*
retuned (a single ε=4 across both cases gives +0.251/+0.439). The honest read:
adaptive wins on robustness across the ISO range, not on peak quality, and it
needs a sensor model (a, b) that is harder to obtain than a scalar. So it is
available and tested, but the studio's shipped path still uses the scalar.

It used to be its own entry, `vice_upscale_noisy_shot`, whole-image only. No
caller in the studio and no gate ever invoked it, and it had no tiled form, so
the mode was unreachable in one shape and missing in the other. Folding it into
the tiled entry removed the dead entry and closed the gap; a native test pins
that the degenerate form (a = 0, k = eps/sqrt(b)) reproduces the scalar path
bit for bit, so nothing was lost by merging.

## PSF opt-in gate

```sh
node tools/eval/check-psf.mjs     # NIMG, SIGMA, ITERS env overrides available
```

H11's PSF-aware mode reconstructs against `y = D·Bσ·x` (lens blur before box
sampling) instead of `y = Dx`. It is opt-in and waives exact sums because
exact box projection would enforce the wrong constraint once `B ≠ I`. The
gate generates blurred LR from Kodak truth, declares σ, and checks ≥+0.25 dB
gain, ≥50% of the gain at σ±0.15, and no per-image regression >0.05 dB.
Current: **+0.271 dB** at σ=0.45 LR px / 24 passes, sensitivity +0.443/−0.077,
worst image +0.049 dB, at ~6.3× the default cost. σ cannot be inferred from
the engine residual, so the UI must ask the user to declare it.

## ISO calibration (noise path)

```sh
bun tools/eval/calibrate-iso.mjs --selftest        # estimator bias, synthetic
bun tools/eval/calibrate-iso.mjs <folder-of-jpegs> # real files with EXIF ISO
```

The noise path derives its eps from EXIF ISO through `eps = 0.5 * k *
sqrt(ISO/100)`, and **k is not yet calibrated against real camera files** — it is
0.90 from a plausibility argument, not a fit. This tool is what closes that:
point it at a folder of ISO-tagged photos and it prints the per-file sigma
estimate (MAD of a 4-neighbour laplacian over the quietest blocks, ignoring
samples next to 8×8 JPEG boundaries) and the fitted k.

`--selftest` quantifies the estimator's own bias on synthetic frames. The
lossless column is measured on the generated samples themselves (no container
round-trip), so it isolates the constant: after the `1/2.5` recalibration it
reads **2.00 / 4.00 / 8.00 / 16.00** at true σ 2/4/8/16, and the script asserts
within 10%. The JPEG column needs `ffmpeg`/`ffprobe`; without them it is skipped
with a message (a real-file calibration exits 2 rather than raising a stack
trace).

Read that as: JPEG q90 suppresses noise at the source, so a real file's measured
sigma is a lower bound on the capture's. The quiet-block selection also removes
most texture, which is why the constant is fitted to the estimator rather than to
the textbook 2.04 for all samples.

## Web 16-bit data path

```sh
bun tools/eval/check-png16.mjs
```

Exercises the modules the studio uses for 16-bit sources without external
tools: `encodePng16` → `decodePng` → `vice_upscale_u16` → `encodePrecisePng` →
`decodePng`, asserting exact 16-bit block sums, a residual under 1e-5, byte-
exact re-encoding and a correctly sized RGBA preview. It runs under `bun`
because the web modules use extensionless TS imports.

The decoder was separately cross-checked against ffmpeg's `rgb48le` output on a
real 16-bit PNG: 0 mismatches over 1,179,648 samples. That check needs an
encoder binary, so it is not part of this script.

## File Layout

```
tools/eval/
├── run-golden.mjs        # Constraint regression runner (Infinity cases)
├── baselines.json        # Stored constraint baselines
├── bench-photos.mjs      # Fidelity bench (corpora, degradations, candidate runs)
├── build-variant.ps1     # isolated experimental WASM build (kernel/stage flags)
├── photo-baselines.json  # Kodak per-case fidelity baselines
├── photo-baselines.<corpus>.json  # Report-only standard-set baselines
├── fetch-sets.mjs        # Download Set5/Set14/BSD100/Urban100 (gitignored)
├── check-16bit.mjs       # 16-bit engine gate (scales 2/3/4/8, sums, residual)
├── check-png16.mjs       # web 16-bit data path (codec ⇄ engine ⇄ codec)
├── check-noise.mjs       # noise path: clean cost, uniform + shot gain, sums
├── check-psf.mjs         # opt-in PSF mode: declared-softness gain + sensitivity
├── check-burst.mjs       # synthetic multi-frame burst fusion quality + exact sums
├── calibrate-iso.mjs     # ISO -> sigma estimator/selftest (needs ffmpeg)
├── lib/images.mjs        # PNG reader, resamplers, degradations
├── lib/metrics.mjs       # PSNR/SSIM/MS-SSIM/ΔE2000/banding
├── lib/corpus.mjs        # corpus paths and baseline naming
├── data/photos/          # Kodak corpus (gitignored)
├── data/sets/            # standard SR sets (gitignored)
└── README.md             # This file
```

## Dependencies

- Node.js ≥ 18 (ES modules; `fs`, `path`, `url`, `zlib` — all built-in;
  `bench-photos.mjs` decodes PNG itself, no image library)
- `web/public/wasm/core.js` + `core.wasm` (Vice WASM binary)
- The Kodak corpus for the default gate (`run-golden.mjs` needs none); standard
  sets are optional via `fetch-sets.mjs`
- `calibrate-iso.mjs` additionally needs `ffmpeg`/`ffprobe` on PATH for JPEG
  decode/probe and for real-file calibration (its synthetic lossless selftest
  runs without them); `--degrade jpeg` also needs `ffmpeg`
- No third-party npm packages
