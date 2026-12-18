# Vice — studio

The Next.js 16 studio for the Vice engine. Product documentation lives in the
[repository README](../README.md); this file covers only working on the app.

## Run

```bash
bun install
bun run dev          # http://localhost:3000
```

The engine is a committed WebAssembly build in `public/wasm` (there is no emsdk
on the deploy target), loaded at runtime by `lib/engine.ts` inside the worker
(`engine/worker.ts`).
If you change anything under `core/`, rebuild it and commit both artifacts:

```bash
../core/wasm-build.ps1        # or ../core/wasm-build.sh
node ../tools/wasm/parity.mjs # fails if the binary no longer matches core/src
```

## Check

```bash
bun run lint                  # ESLint + tsc --noEmit
bun run build                 # production build + service-worker precache
bun run e2e                   # e2e (build first); exits with a real status code
bun run e2e --ui              # e2e in watch/UI mode
```

## E2E

Run `bun run e2e`, not `bunx playwright test`. The wrapper in
`scripts/e2e.mjs` starts the server, waits until it answers, then runs
Playwright with the server already up.

That ordering is not cosmetic. When Playwright spawns the server itself, the run
reports its results and then **never exits** on Node 24 / Windows — it waits on a
child it cannot reap. Measured on this repo: spawning the server hangs after
"N passed" every time; with the server already listening the same suite exits in
~2s with code 0. `next start` is single-process and dies cleanly on kill, so the
fault is in the spawn/reap path, not the server or its config.

Because of that, earlier results in this repo's history were read out of logs
rather than from an exit code. The wrapper fixes that: it propagates Playwright's
status, verified by making a test fail on purpose (EXIT=1) and restoring it
(EXIT=0).

A stale `next start` from an earlier session can still serve old chunks.
`bun run e2e` reuses whatever holds port 3102, so kill it if results look stale.

## Layout

- `app/` — PWA shell, manifest, service-worker registration.
- `domain/` — shared vocabulary: image/job types and policies; imports nothing.
- `application/` — the workspace session: job lifecycle, options, batch, typed errors.
- `features/studio/` — React components: workspace, top bar, command bar, viewport, dropzone, export dialog.
- `platform/` — decode/export adapters: canvas + 16-bit PNG, EXIF metadata, encoders.
- `lib/` — codecs and pure helpers: PNG, EXIF parsing, 16-bit samples, verify, diff.
  16-bit PNG samples are treated as sRGB; a file with non-sRGB gamma, an ICC
  profile, or a transparency chunk is refused with a clear message instead of
  having its colour silently shifted. An eXIf orientation tag rotates the
  full-depth samples before preview, reconstruction and export. 8-bit sources
  stay on the colour-managed canvas path.
- `engine/` — facade (plan/execute), memory model, tiling, worker + protocol, WASM bindings.

## UI system

- **Theme:** light neutral chrome (`#fafaf9` / `#ffffff`) around a color-neutral
  dark image stage (`#111113`). Tokens live in `app/globals.css`; the canvas
  never carries the chrome color.
- **Type and rhythm:** Inter; 11/12/13/14/16/20px roles; 4px spacing; 4/6/8px
  radii; 1px rules. No gradients, blur, or chrome shadows.
- **One primary action per state:** Upscale before a result, Export after it,
  Cancel while working. Advanced and Export are progressive-disclosure
  surfaces, never part of the default dock.
- **Feedback:** real tile count and percentage when the engine reports them;
  an indeterminate line plus elapsed time when it does not. No fake numbers.
- **Accessibility:** visible focus rings, dialogs trap focus and close on
  Escape, the canvas is a keyboard slider, and every icon-only control has a
  label. The drop target contains no nested interactive controls.

With **Batch** on, dropping multiple files upscales them one at a time (instead
of fusing them as a burst) and keeps each result in a tray with its own
download button.

The studio also exposes an opt-in softness control for camera-blurred inputs:
the user declares σ in LR pixels and the engine reconstructs against a blurred
forward model. It costs a few times the default loop (2× ~3–4×, 4× ~3×; 8×
fits through 2→4 and a bicubic 2× interpolation), is capped by the existing
input and memory limits, and is badged "sums waived" — it deliberately does
not honour the exact block-sum guarantee. It is never auto-armed and cannot be
combined with the noise path. Measured on 24 Kodak images at σ=0.45:
**+1.14 dB at 2×**, **+0.49 dB at 4×**, **+0.31 dB at 8×** over the exact-sum
path; 2× sigma mis-declaration by ±0.15 still gains +0.63/+0.88 dB, and 8×
still gains +0.19/+0.15 dB.