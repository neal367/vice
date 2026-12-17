# Glossary — Deterministic Image Reconstruction (Vice)

## Forward model

- **HR signal (x)**: unknown high-resolution image we reconstruct.
- **LR observation (y)**: measured low-resolution input. Model: `y = DHx + n`.
- **Degradation operator (H)**: blur / optical / pre-sampling filter applied before sampling.
- **Sampling operator (D)**: downsampling / decimation from HR grid to LR grid.
- **Noise (n)**: measurement error, quantization, compression artifacts.
- **Forward residual**: `||DHx* − y||` — reconstruction simulated back through forward model vs observation. Primary consistency metric.

## Reconstruction

- **Range space**: component of HR estimate determined by LR observation (must match y through DH).
- **Null space**: component invisible to D (high frequencies D kills). Only place "detail" can live without breaking consistency. Any null-space addition is assumption, not recovered information.
- **Exact reconstruction constraint**: every s×s output block sums to s²× source byte (box D). Shipped engine guarantee via clamp-aware box projection + integer-exact quantization.
- **Detail calibration**: null-space prior applied after IBP and before the exact quantizer; scales each s×s block's deviation from its LR sample by a local-variance gain and guards it tightly to the local 3×3 LR range. On 16-bit sources, neighbourhoods containing sub-level samples keep gain ≥1 so fine detail is not shrunk. Preserves block sums via the quantizer.
- **Back-projection (IBP)**: iterative correction `x ← x + P(y − DHx)` with back-projection kernel P. Irani-Peleg lineage.
- **Frequency-consistent reconstruction**: candidate HR accepted only when `DHx* ≈ y` within bound. Closed loop, not open-loop interpolation.
- **Local Reconstruction Complexity (hypothesis)**: minimal local model order explaining a neighborhood without unsupported HF energy. Unvalidated — must be defined, tested, falsified.
- **Ringing**: Gibbs / truncation overshoot near edges from finite-support sinc approximations. Treated as optimization constraint, not post-filter.
- **Seam**: block-boundary gradient ratio (streaming artifact metric). Lower is better.

## Regularization

- **Tikhonov**: quadratic smoothness penalty, global λ. Stable but blurs edges.
- **Total variation (TV)**: L1-of-gradient penalty, edge-preserving, staircasing risk.
- **Adaptive regularization (hypothesis)**: `λ = f(local frequency, gradient, curvature, noise, alias risk)` per region. Must beat fixed-λ on metrics, not just look sharper.
- **Error-bounded sharpening**: sharpening allowed only while `DHx* ≈ y` holds. Halos that break consistency are rejected.

## Pipeline

- **Tile**: fixed output partition (512 px source cells) with a halo, rendered by
  one worker; tiles stitch bit-exactly against a whole-image run (scales 2/3/4).
- **Tiled entry**: an ABI function that accepts the global per-channel clamp
  range so a tile reproduces the whole-image result bit-exactly. Exported names
  keep the historical `ranged` spelling (`vice_upscale_ranged*`) because the ABI
  is frozen; product and web code call it the tiled lane.
- **Depth16 path**: the full-depth 16-bit PNG source/result lane. Samples stay
  at 16 bits through decode, reconstruction and export; the 8-bit preview is
  derived for display only. This is the former internal `precise` naming.
- **Lane**: one worker slot running a tile (or a whole-image job). The lane count
  is bounded by the memory model, not by the CPU count alone.
- **Halo**: extra input pixels beyond the owned tile needed for kernel support +
  smooth passes.
- **Baselines**: eval legs — the engine vs fixed kernels (Lanczos-3, bicubic,
  Mitchell), each scored through the same exact-sum quantiser.

## Banned (never in this program)

AI, machine learning, neural networks, generative models, trained models, learned priors, neural inference, diffusion, embeddings, model-based hallucination. Reconstruction depends only on observed image + mathematically defined priors + deterministic algorithms + stated assumptions.
