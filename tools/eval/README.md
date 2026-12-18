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
# Gate default scales 2x/3x/4x; fails if any case drops >0.05 dB PSNR,
# >0.05 dB RGB, >0.10 dB chroma, gains >0.05 ΔE2000, or rings >0.15 levels/px more
node tools/eval/bench-photos.mjs

# Show per-image rows
node tools/eval/bench-photos.mjs --verbose

# 8x is gated against the same baseline file as a separate (heavier) pass
bun run bench:photos:8x

# Re-baseline after an intentional algorithm change (merge selected scales)
node tools/eval/bench-photos.mjs --update
node tools/eval/bench-photos.mjs --scales 8 --update

# Other scales/limits (3x center-crops images whose dimensions are not divisible
# by 3, so Kodak actually produces cases instead of silently skipping all of them)
node tools/eval/bench-photos.mjs --scales 2,3,4,8 --limit 6

# Candidate engine through the same harness (no gate; write per-case JSON)
node tools/eval/bench-photos.mjs --engine .scratch/probe/out/core.js \
  --scales 2,3,4 --no-gate --json .scratch/probe/results/exp.json

# Realistic LR degradations and extra metrics (colour metrics are always on)
node tools/eval/bench-photos.mjs --degrade blur:0.6 --scales 2 --metrics ms-ssim,de2000
node tools/eval/bench-photos.mjs --degrade yuv420 --scales 2
node tools/eval/bench-photos.mjs --degrade jpeg:8 --scales 2   # needs ffmpeg

# Standard held-out sets (download once; gitignored, manifests generated)
node tools/eval/fetch-sets.mjs --sets set5,set14
node tools/eval/bench-photos.mjs --corpus set5,set14
bun run check:corpus                     # verify any downloaded corpus

# Score Lanczos-3 / bicubic / Mitchell through the same quantiser (~3 min with 24 images)
node tools/eval/bench-photos.mjs --scales 2,4 --baselines
```

`--baselines` answers "is the loop actually worth it?" on the same cases: each
fixed kernel is upsampled with the engine's own edge and weight conventions,
then quantised s×s at a time under the identical exact-sum contract, so the
difference is purely how samples between grid points get chosen. Current
numbers (24 images, 48 cases):

| scale | engine | lanczos3 | bicubic | mitchell |
|---|---|---|---|---|
| 2× | 29.90 | 29.60 (−0.30) | 29.50 (−0.40) | 29.44 (−0.46) |
| 4× | 25.88 | 25.56 (−0.32) | 25.55 (−0.33) | 25.52 (−0.36) |

So the engine buys **+0.30 dB at 2× and +0.32 dB at 4×** over the best fixed
kernel here (the guarded loop contributes ~0.18/0.20 dB; the variance-calibrated
detail prior and tangent post-pass add the rest). The margin is real but
small, and it is not where the product's value lives — the guarantees are.
Treat these baselines as the control group for future hypotheses: anything
that cannot beat bicubic + exact sums by a clear margin is not buying quality.

**Method.** LR = s×s box mean of the truth — the operator the engine assumes.
PSNR is measured on luma Y against the truth (fidelity, not consistency).
*Edge* PSNR uses the top-decile gradient mask, fixed by the truth so runs stay
comparable. *Ringing* is the mean overshoot beyond the truth's own 3×3 range in
levels/pixel. Colour inputs also record RGB PSNR, chroma PSNR and CIEDE2000, so
channel-independent detail/color regressions cannot hide behind luma. The gate
fails a case on any of: PSNR drop >0.05 dB, RGB drop >0.05 dB, chroma drop
>0.10 dB, ΔE2000 growth >0.05, edge-PSNR drop >0.05 dB, ringing growth >0.15,
SSIM drop >0.002, a broken exact-sum contract, or a forward residual above
1e-9 (normal runs are ~1e-14). The baseline file stores all scales; a gate run
only checks the scales selected for that run, so default `2,3,4` and the `8`
pass share one honest baseline.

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
| box | 29.90 | 29.60 (+0.30) |
| bicubic | 29.87 | — |
| Gaussian 0.6 + box | 26.91 | 26.90 (+0.01) |

The blur row is the honest test: the box advantage collapses to **+0.01 dB**.
A change that only moves the box row is optimizing the contract, not the photo
model. The blur run is gated by `photo-baselines.blur06.json`; re-baseline it
with `--degrade blur:0.6 --scales 2 --update` after an intentional change.

**Extended measurement.** The same harness also supports:

- RGB PSNR, chroma PSNR and CIEDE2000 are recorded and gated for every colour
  case by default; `--channels` is only a JSON label now.
- `--metrics ms-ssim,banding` — MS-SSIM and a deterministic banding proxy
  (second-difference energy in the flattest half of the truth) remain
  report-only extras.
- `--degrade bicubic|blur:SIGMA|yuv420|jpeg:Q` — anti-aliased bicubic LR,
  linear-light Gaussian blur (SIGMA in LR pixels) before box sampling, 4:2:0
  chroma subsampling, and an optional ffmpeg JPEG round-trip (`Q` is ffmpeg
  `q:v` 2..31; skipped/failed loudly when ffmpeg is absent).
- `--corpus kodak,set5,set14,bsd100,urban100` and `fetch-sets.mjs` — Kodak is
  the committed gate; Set5/Set14 have tracked held-out baselines
  (`photo-baselines.set5.json`, `.set14.json`); BSD100/Urban100 remain
  report-only until promoted. All live under the gitignored `data/sets/`.
- `--engine CORE.js`, `--json PATH`, `--perf` — candidate runs and per-case
  ms/heap measurement.
- Scales that do not divide an image (3× on 768×512) are measured on a
  deterministic center crop, so a scale cannot silently check zero cases.

The extra report-only metrics (`ms-ssim`, `banding`) are stored by `--update`,
so do not run `--update` during an experiment. Compare the candidate's per-case
JSON against the unchanged shipped baseline.

### Quantizer E4 (rejected 2026-12)

`VICE_EXPERIMENT_QUANTIZER=1` (`build-variant.ps1 -Quantizer`) spends the ±1
round-off correction on the flattest in-block samples instead of the largest
fractional headroom. On 24 Kodak images at 2×/4× it lost fidelity:
PSNR **27.800 vs 27.857 dB**, ringing **0.193 vs 0.159 levels/px**, SSIM
**0.8186 vs 0.8198** (RGB 27.745, chroma 46.311, ΔE2000 2.577). The disabled
hook stays in `api.cpp` for experiments; the default quantizer remains the
L2-greedy largest-fractional donor, which is PSNR-optimal under exact sums.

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

Reference numbers on the shipped build: mean PSNR **27.763 dB**, edge
**21.146 dB**, ringing **0.137 levels/px**, SSIM **0.8184**, RGB **27.714 dB**,
chroma **46.763 dB**, ΔE2000 **2.546** over 72 cases (24 images × 2×/3×/4×).
The 2×/4× subset (48 cases) is **27.891 dB**, ringing **0.156**; 3× is
**27.508 dB**, ringing **0.099**; and 8× is **23.583 dB**, ringing **1.465**,
SSIM **0.5609**, gated by `bun run bench:photos:8x`.

The 8× gap is predictive-prior-limited: scale-specific detail strength, flat
shrink, expansion, guard cap, eta2, extra stage-8 iterations, kernel
footprints, inside-block frequency/subblock attenuation, intermediate-stage
detail calibration, direct/2×-initialized and blended 8× priors, HR
neighbor-range guards, fixed-kernel blends, nonlocal detail averaging and
4×→8× directional/cubic upsampler blends were all neutral or worse in probes.
A per-block scalar gain oracle has headroom (+0.64 dB on 4 images) but neither
local LR features nor output-derived ratio/kurtosis/gradient features predict
which blocks need shrink vs expansion (held-out linear fits: ≤0 dB).

A local **4×/8× tangent-smoothing** post-pass is shipped for both the 8-bit
and 16-bit paths: after the exact quantizer, it averages each HR sample toward
its two bilinear neighbours along the LR structure-tensor tangent (`3/8`
LR-pixel offset, coherence weight `coh^1.5`, two passes) and re-pins every
block through the same exact quantizer. It adds **+0.068 dB at 4×** and
**+0.055 dB at 8×** on 24 Kodak images (**+0.197 / +0.163 dB** Set5, **+0.107 /
+0.086 dB** Set14). At 4×/8× Kodak: edge PSNR **+0.077 / +0.050 dB**, ringing
**−0.006 / −0.030** levels/px, SSIM **+0.0023 / +0.0035**, exact block sums
still 0, worst gated image **−0.010 / −0.011 dB**. The 16-bit path applies the
same pass in 16-bit sample units and keeps exact 16-bit block sums. Tangent
smoothing
at 2× was mixed and 3× had worst-image regressions beyond 0.02 dB, so neither
ships. The null-space detail calibration plus tight local-range guard account
for the remaining gain over the loop and lower ringing; blur sensitivity is
neutral (+0.01 dB mean, worst case within 0.02 dB). Report-only validation on
BSD100/Urban100 gives mean tangent gains of **+0.063 / +0.139 dB at 4×** and
**+0.055 / +0.089 dB at 8×**; a few dense-pattern images regress (worst −0.056
dB at 4× and −0.216 dB on one Urban100 8× image), so those corpora stay
report-only.

**Corpus verification.** Every bench run verifies the selected files against
its manifest (byte count + SHA-256) before measuring. The tracked Kodak manifest
is `manifests/kodak.json`; fetched sets carry their own `manifest.json`. A
stale `kodim04`/`kodim23` download caused false regressions earlier, so
mismatches now fail fast with a clear message. Check any downloaded corpora
with `bun run check:corpus`; re-download Kodak with the commands above when
verification reports a mismatch.

**Held-out validation (Set5/Set14).** `bun run fetch:sets` downloads Set5 and
Set14 from the documented mirror and writes per-set manifests; gitignored
files stay out of the repository. `bun run bench:photos:sets` gates the same
2×/3×/4× box protocol against tracked `photo-baselines.set5.json` and
`photo-baselines.set14.json`. Current mean PSNR: **Set5 31.05 dB**,
**Set14 27.51 dB** (ringing 0.133 / 0.137). `bun run bench:photos:sets:8x`
gates the 8× cases in the same baseline files: **Set5 23.94 dB**, **Set14
22.21 dB** (ringing 2.395 / 1.985). This is the held-out check against
overfitting to the 24 Kodak images; expand a prior's tuning only after it
generalizes here.

The larger sets are available report-only via
`node tools/eval/fetch-sets.mjs --sets bsd100,urban100` (100 HR images each;
each manifest records the source URL, dimensions and SHA-256). Current
report-only means at 4×/8×: **BSD100 25.210 / 22.795 dB** (ringing 0.216 /
1.378, SSIM 0.7171 / 0.5108), **Urban100 22.072 / 19.301 dB** (ringing 0.696 /
3.453, SSIM 0.7029 / 0.4349). 2×/3× are unaffected by the tangent post-pass.
They stay report-only until a subset is deliberately promoted; `bun run
check:corpus` verifies all downloaded sets.

## 16-bit gate

```sh
node tools/eval/check-16bit.mjs
```

Reconstructs a synthetic 16-bit image whose fine structure (amplitude 180/65535,
i.e. 0.7 of an 8-bit level) is invisible after 8-bit rounding, then asserts
exact 16-bit block sums, a forward residual under 1e-5, >+1 dB over the 8-bit
path at 2×, and >+0.5 dB over the 8-bit path at 3×/4×/8×. It runs scales 2, 3,
4 and 8 (the whole product surface).
Current numbers at 2×: **63.34 dB** vs **55.19 dB** (+8.15); every scale keeps
exact sums and a residual near 1e-14 and beats the 8-bit path
(3× +3.88, 4× +2.85, 8× +0.92 dB). The 16-bit path keeps gain ≥1 for
neighbourhoods with sub-level samples so fine detail is preserved instead of
shrunk toward the block mean; pure 8-bit content lifted to 16-bit (integer
level samples) follows the original law. It also checks the ABI version, so it
fails loudly if the WASM and the JS layer drift apart.

## Noise gate

```sh
bun tools/eval/check-noise.mjs
```

Holds the claims of the opt-in noise path: the default entry still keeps exact
block sums, enabling the mode with ε=0 changes clean input by <0.10 dB, ε≈σ/2
gains >0.10 dB on σ=8 noisy input (currently +0.23), and the EXIF ISO reader
(little- and big-endian) plus the ISO→ε mapping are sane. It also reports the
deliberate downside — over-declaring ε on a clean image costs ~0.31 dB — because
that is the risk the UI has to communicate.

## Noise gate: two noise models

`check-noise.mjs` scores the opt-in noise path under **uniform gaussian** noise
(the easy case) and under **shot noise** (sigma grows with signal, plus a read
floor), which is what real sensors produce. The distinction matters: uniform
noise flatters the mode, and an early version of this gate passed on it alone
while the shot-noise gain was +0.04 dB.

Measured sweep at 2× over 10 corpus images, gain vs the exact-sum path:
the table below is the earlier sweep that established the trend; the gate itself
now runs **24 images** at the σ 3→10.5 regime and reports **+0.159 dB at eps 4**
(+0.123 at eps 2), plus **+0.231 dB** on uniform σ 8.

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
node tools/eval/check-psf.mjs     # NIMG, SCALE, SIGMA, ITERS, ETA2 env overrides available
```

H11's PSF-aware mode reconstructs against `y = D·Bσ·x` (lens blur before box
sampling) instead of `y = Dx`. It is opt-in and waives exact sums because
exact box projection would enforce the wrong constraint once `B ≠ I`. The
gate generates blurred LR from Kodak truth, declares σ, and checks ≥+0.25 dB
gain, **both** σ±0.15 sides retaining ≥50% of the oracle gain and neither
regressing >0.02 dB, plus no per-image oracle regression >0.05 dB.
Current: **+1.141 dB** at σ=0.45 LR px / 16 passes / eta2=0.10 on 24 Kodak
images; sigma ±0.15 sensitivity **+0.632 / +0.877 dB**, worst image
**+0.761 dB**, at ~3.3–3.9× the default cost. With the shipped eta2, 24
passes measures +1.180 dB (+0.039 dB for ~1.4× the 16-pass cost), so 16 stays
the default; the row-major f64x2 blur rewrite keeps output byte-identical
(characterization 12/12) and cuts the shipped cost from ~5×.

The shipped edge-overshoot penalty is `PSF_ETA2_DEFAULT = 0.10`, not the box
path's 0.50: the PSF forward model already constrains edge overshoot, so 0.50
under-restored edges. On 24 Kodak images at 2×, eta2 0 / 0.10 / 0.50 gives
mean PSNR 29.162 / 29.145 / 28.869 dB and ringing 0.065 / 0.022 / 0.012
levels/px (exact path 28.004 dB / 0.011). The held-out Set5/Set14 sweeps over
2×/3×/4× agree: eta2 0.10 mean gains are **+0.73 to +1.65 dB** (worst image
+0.32 dB, no regressions), while eta2=0's 2× ringing is 2–4× higher (e.g.
Set5 0.111 vs 0.030).

At 4× (`SCALE=4 NIMG=6`): +0.494 dB oracle gain, sigma ±0.15 +0.292/+0.314 dB,
worst +0.336 dB, ~2.8× cost (the exact baseline now includes the 4× tangent
post-pass) — positive on both sides; the script applies the stricter
half-oracle gate at 2× and a positive/no-regression bar at other scales. At 8×
(`SCALE=8 NIMG=24`): the fit runs through the 2→4 stages and one bicubic 2×
interpolation; **+0.314 dB** oracle, sigma ±0.15 **+0.190/+0.149 dB**, worst
image **+0.145 dB**, at ~0.61× the exact 8× cost (fewer stages). It passes the
scale gate and the studio offers PSF at 2×–8× within the existing caps. σ
cannot be inferred from the engine residual, so the UI must ask the user to
declare it. The adjoint blur runs at LR pixel spacing (σ_lr), not HR spacing;
applying σ_hr on the LR grid over-smoothed by the scale factor and made
over-declared sigma lose quality.

### Local performance guard (no CI)

```sh
bun run check:perf
```

Measures the 16-pass PSF lane relative to the default exact-sum path on the
same Kodak inputs and scale; the relative ratio cancels absolute machine speed
and catches regressions such as losing the row-major f64x2 blur rewrite. The
shipped ratios measure ~3.3–4.0× at 2× and ~2.5–3.0× at 4× across local runs
(the 4× original path now includes tangent smoothing; the pre-rewrite PSF build
was ~5×/~6.5×); the local guard fails if the median ratio exceeds **4.5×** at
2× or **5.5×** at 4×. Override with
`NIMG=6 NIMG4=3 REPS=3` or `PSF_2X_MAX_RATIO` / `PSF_4X_MAX_RATIO`. This is an
optional local check only;
it is not a CI job.

## ISO calibration (noise path)

```sh
bun tools/eval/calibrate-iso.mjs --selftest        # estimator bias, synthetic
bun tools/eval/calibrate-iso.mjs <folder-of-jpegs> # real files with EXIF ISO
```

The noise path derives eps from EXIF ISO through `eps = 0.5 * k *
sqrt(ISO/100)`. **k = 0.20** is calibrated on 12 real ISO-tagged camera JPEGs
(ISO 200–12800, three camera models; Wikimedia Commons originals) and yields
`eps = 0.10 * sqrt(ISO/100)`; the per-file sigma/k table, source URLs and
SHA-256s live in `manifests/iso-calibration.json`. The old 0.90 was a
plausibility constant, not a fit. These are file-level JPEG measurements after
camera noise reduction/compression (a lower bound on raw sensor noise); the
sample is small, so the UI keeps the mode opt-in, never auto-arms it, and shows
the applied eps.

The tool prints the per-file sigma estimate (MAD of a 4-neighbour laplacian over
the quietest blocks, ignoring samples next to 8×8 JPEG boundaries) and the fitted
k; `--json REPORT.json` writes the machine-readable table. Real-file mode uses
`ffmpeg`/`ffprobe` when they are on PATH and otherwise falls back to the web
workspace's `sharp` install, so no separate decoder is needed in a normal repo
checkout.

`--selftest` quantifies the estimator's own bias on synthetic frames. The
lossless column is measured on the generated samples themselves (no container
round-trip), so it isolates the constant: after the `1/2.5` recalibration it
reads **2.00 / 4.00 / 8.00 / 16.00** at true σ 2/4/8/16, and the script asserts
within 10%. The JPEG column uses `ffmpeg` when present and `sharp` otherwise;
only when neither is available is it skipped (a real-file calibration exits 2
rather than raising a stack trace).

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
├── photo-baselines.json  # Kodak box per-case fidelity baseline (scales 2/3/4/8)
├── photo-baselines.blur06.json  # Kodak blur:0.6 2x baseline
├── photo-baselines.set5.json / .set14.json  # Held-out set gates
├── manifests/kodak.json  # Tracked Kodak SHA-256/size manifest
├── manifests/iso-calibration.json  # Real-camera ISO fit (k=0.20)
├── verify-corpus.mjs     # Verify any downloaded corpora against manifests
├── fetch-sets.mjs        # Download Set5/Set14/BSD100/Urban100 (gitignored)
├── check-16bit.mjs       # 16-bit engine gate (scales 2/3/4/8, sums, residual)
├── check-png16.mjs       # web 16-bit data path (codec ⇄ engine ⇄ codec)
├── check-noise.mjs       # noise path: clean cost, uniform + shot gain, sums
├── check-psf.mjs         # opt-in PSF mode: declared-softness gain + sensitivity
├── check-perf.mjs        # local performance guard: PSF/default ratio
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

- Node.js ≥ 18 (ES modules; `crypto`, `fs`, `path`, `url`, `zlib` — all built-in;
  `bench-photos.mjs` decodes PNG itself, no image library)
- `web/public/wasm/core.js` + `core.wasm` (Vice WASM binary)
- The Kodak corpus for the default gate (`run-golden.mjs` needs none); standard
  sets are optional via `fetch-sets.mjs`
- `calibrate-iso.mjs` uses `ffmpeg`/`ffprobe` when on PATH for JPEG decode/probe
  and falls back to the web workspace's `sharp` install; `--degrade jpeg` still
  needs `ffmpeg`
- No third-party npm packages
