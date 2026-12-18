#!/usr/bin/env node
// Local performance guard (no CI required): PSF cost relative to the default
// exact-sum path on the same inputs/scale. The ratio cancels absolute machine
// speed and catches regressions such as losing the row-major f64x2 blur.
//
//   node tools/eval/check-perf.mjs
//   NIMG=6 REPS=3 node tools/eval/check-perf.mjs
//
// Thresholds are deliberately loose (shipped ~3.3x at 2x, ~4.2x at 4x; the
// pre-rewrite build was ~5x / ~6.5x). Per-scale median ratio must stay under
// PSF_2X_MAX_RATIO (4.5) / PSF_4X_MAX_RATIO (5.5).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { readPNG, boxDown, gaussBlurLinear } from "./lib/images.mjs";
import { corpusDir, listCorpus, verifyCorpus } from "./lib/corpus.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DIR = corpusDir(HERE, "kodak");
const WASM = path.join(HERE, "../../web/public/wasm/core.js");
const SIGMA = 0.45;
const ITERS = 16;
// Matches PSF_ETA2_DEFAULT (core/src/psf.h) and web/lib/engine.ts.
const ETA2 = 0.1;
const NIMG = Math.max(1, Number(process.env.NIMG || 4));
const NIMG4 = Math.max(1, Number(process.env.NIMG4 || 2));
const REPS = Math.max(1, Number(process.env.REPS || 2));
const THRESHOLDS = [
  { scale: 2, limit: Number(process.env.PSF_2X_MAX_RATIO || 4.5), nimg: NIMG },
  { scale: 4, limit: Number(process.env.PSF_4X_MAX_RATIO || 5.5), nimg: NIMG4 },
];

if (!fs.existsSync(DIR)) {
  console.error(`No Kodak corpus at ${path.relative(path.resolve(HERE, "../.."), DIR)} — see tools/eval/README.md`);
  process.exit(1);
}
const allFiles = listCorpus(DIR);
const maxN = Math.max(...THRESHOLDS.map((t) => t.nimg));
const files = allFiles.slice(0, Math.min(maxN, allFiles.length));
const vcheck = verifyCorpus(HERE, "kodak", { files, allowMissing: true });
if (!vcheck.ok) {
  console.error("corpus verification failed for kodak:");
  for (const err of vcheck.errors) console.error("  " + err);
  process.exit(1);
}

const mod = await import(pathToFileURL(WASM).href);
const core = await mod.default();
if (core._vice_abi_version() !== 12) {
  console.error("WASM ABI mismatch: " + core._vice_abi_version() + " (want 12)");
  process.exit(1);
}

function run(scale, lrBytes, lw, lh, ch, psf) {
  const ow = lw * scale, oh = lh * scale;
  const pin = core._malloc(lrBytes.length), pout = core._malloc(ow * oh * ch);
  if (!pin || !pout) throw new Error("WASM OOM");
  core.HEAPU8.set(lrBytes, pin);
  const t0 = performance.now();
  const rc = psf
    ? core._vice_upscale_psf(pin, lw, lh, ch, scale, pout, SIGMA, ITERS, ETA2)
    : core._vice_upscale(pin, lw, lh, ch, scale, pout);
  const ms = performance.now() - t0;
  core._free(pin);
  core._free(pout);
  if (rc !== 0) throw new Error("engine rc=" + rc);
  return ms;
}

const prepared = [];
for (const file of files) {
  const img = readPNG(path.join(DIR, file));
  if (img.ch !== 3) continue;
  prepared.push({ file, img });
}

let failed = false;
for (const { scale, limit, nimg } of THRESHOLDS) {
  const rows = [];
  let warmed = false;
  for (const { file, img } of prepared.slice(0, nimg)) {
    const blurred = gaussBlurLinear(img.data, img.w, img.h, img.ch, SIGMA * scale);
    const lrF = boxDown(blurred, img.w, img.h, scale, img.ch);
    const lr8 = Uint8Array.from(lrF, (x) => Math.max(0, Math.min(255, Math.round(x))));
    const lw = img.w / scale, lh = img.h / scale, ch = img.ch;
    if (!warmed) {
      run(scale, lr8, lw, lh, ch, false);
      run(scale, lr8, lw, lh, ch, true);
      warmed = true;
    }
    const base = [], psf = [];
    for (let r = 0; r < REPS; r++) {
      // Alternate order to reduce bias from warm-up/thermal drift.
      if (r % 2 === 0) { base.push(run(scale, lr8, lw, lh, ch, false)); psf.push(run(scale, lr8, lw, lh, ch, true)); }
      else { psf.push(run(scale, lr8, lw, lh, ch, true)); base.push(run(scale, lr8, lw, lh, ch, false)); }
    }
    const b = Math.min(...base), p = Math.min(...psf);
    rows.push({ file, baseMs: b, psfMs: p, ratio: p / b });
  }
  const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };
  const ratio = median(rows.map((r) => r.ratio));
  const ok = ratio <= limit;
  const means = (k) => rows.reduce((s, r) => s + r[k], 0) / rows.length;
  console.log(
    `PSF ${scale}x: base ${means("baseMs").toFixed(1)}ms, psf ${means("psfMs").toFixed(1)}ms, ` +
    `median ratio ${ratio.toFixed(2)}x (limit ${limit.toFixed(2)}x) ${ok ? "ok" : "FAIL"}`,
  );
  for (const r of rows)
    console.log(`  ${r.file}: base ${r.baseMs.toFixed(1)}ms psf ${r.psfMs.toFixed(1)}ms ratio ${r.ratio.toFixed(2)}x`);
  if (!ok) failed = true;
}
console.log(failed ? "PERF GUARD FAIL" : "PERF GUARD PASS");
process.exit(failed ? 1 : 0);
