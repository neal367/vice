#!/usr/bin/env node
// H11 PSF-aware reconstruction gate (opt-in, sums deliberately waived).
//
// Generates camera-blurred LR from the Kodak truth (Gaussian blur in linear
// light at HR, then box decimation), compares the shipped exact-sum path with
// vice_upscale_psf at a DECLARED sigma, and checks sensitivity to sigma error.
// Default run uses all 24 Kodak images. Gate requires >=+0.25 dB oracle gain,
// both sigma +/-0.15 sides retaining >=50% of oracle gain and neither
// regressing >0.02 dB, and no per-image oracle regression >0.05 dB (at 2x;
// other SCALE values use the lighter positive-gain/no-regression bar).
// Nothing is auto-armed and no baseline is written (acceptance gate).
//
// Shipped eta2 default is 0.10 (PSF_ETA2_DEFAULT; override with ETA2).
//   node tools/eval/check-psf.mjs
//   NIMG=12 SCALE=4 SIGMA=0.45 ITERS=16 ETA2=0.1 node tools/eval/check-psf.mjs

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { readPNG, boxDown, gaussBlurLinear } from "./lib/images.mjs";
import { psnr, toY } from "./lib/metrics.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const WASM = path.join(ROOT, "web/public/wasm/core.js");
const DIR = path.join(HERE, "data/photos");
const NIMG = Number(process.env.NIMG || 24);
const SIGMA = Number(process.env.SIGMA || 0.45);
const ITERS = Number(process.env.ITERS || 16);
const SCALE = Number(process.env.SCALE || 2);
// Matches PSF_ETA2_DEFAULT (core/src/psf.h) and web/lib/engine.ts.
const ETA2 = Number(process.env.ETA2 ?? 0.1);

const core = await (await import(pathToFileURL(WASM).href)).default();
if (core._vice_abi_version() !== 12) {
  console.error("ABI mismatch: " + core._vice_abi_version());
  process.exit(1);
}
if (typeof core._vice_upscale_psf !== "function" || typeof core._vice_psf_last_residual !== "function") {
  console.error("WASM build does not export the PSF extension");
  process.exit(1);
}

function run(inBytes, w, h, ch, psf, sigma) {
  const ow = w * SCALE, oh = h * SCALE;
  const pin = core._malloc(inBytes.length), pout = core._malloc(ow * oh * ch);
  if (!pin || !pout) throw new Error("WASM OOM");
  core.HEAPU8.set(inBytes, pin);
  const t0 = performance.now();
  const rc = psf
    ? core._vice_upscale_psf(pin, w, h, ch, SCALE, pout, sigma, ITERS, ETA2)
    : SCALE === 8
      ? core._vice_upscale_progressive(pin, w, h, ch, SCALE, pout)
      : core._vice_upscale(pin, w, h, ch, SCALE, pout);
  const ms = performance.now() - t0;
  if (rc !== 0) { core._free(pin); core._free(pout); throw new Error("rc=" + rc); }
  const out = Uint8Array.from(core.HEAPU8.subarray(pout, pout + ow * oh * ch));
  core._free(pin); core._free(pout);
  return { out, ms };
}

const files = fs.readdirSync(DIR).filter((f) => /\.png$/i.test(f)).sort().slice(0, NIMG);
const rows = [];
for (const file of files) {
  const img = readPNG(path.join(DIR, file));
  if (img.ch !== 3) continue;
  const truth = toY(img.data, img.ch);
  const blurred = gaussBlurLinear(img.data, img.w, img.h, img.ch, SIGMA * SCALE);
  const lr = boxDown(blurred, img.w, img.h, SCALE, img.ch);
  const bytes = Uint8Array.from(lr, (x) => Math.max(0, Math.min(255, Math.round(x))));
  const lw = img.w / SCALE, lh = img.h / SCALE;
  const base = run(bytes, lw, lh, img.ch, false, 0);
  const oracle = run(bytes, lw, lh, img.ch, true, SIGMA);
  const low = run(bytes, lw, lh, img.ch, true, Math.max(0, SIGMA - 0.15));
  const high = run(bytes, lw, lh, img.ch, true, SIGMA + 0.15);
  const p = (o) => psnr(toY(o, img.ch), truth);
  rows.push({
    file,
    base: p(base.out),
    oracle: p(oracle.out),
    lowSigma: p(low.out),
    highSigma: p(high.out),
    msBase: base.ms,
    msOracle: oracle.ms,
  });
}

const mean = (f) => rows.reduce((s, r) => s + f(r), 0) / rows.length;
const base = mean((r) => r.base);
const oracle = mean((r) => r.oracle);
const gain = oracle - base;
const lowGain = mean((r) => r.lowSigma) - base;
const highGain = mean((r) => r.highSigma) - base;
const worst = Math.min(...rows.map((r) => r.oracle - r.base));
const ratio = mean((r) => r.msOracle / r.msBase);

console.log(`PSF acceptance, ${rows.length} images, ${SCALE}x, sigma ${SIGMA} LR px, ${ITERS} iters, eta2 ${ETA2}`);
console.log(`  exact-sum path ${base.toFixed(2)} dB | psf oracle ${oracle.toFixed(2)} dB | gain +${gain.toFixed(3)} dB`);
console.log(`  sigma -0.15 gain ${lowGain >= 0 ? "+" : ""}${lowGain.toFixed(3)} | sigma +0.15 gain ${highGain >= 0 ? "+" : ""}${highGain.toFixed(3)}`);
console.log(`  worst per-image gain ${worst >= 0 ? "+" : ""}${worst.toFixed(3)} | time ratio ${ratio.toFixed(2)}x`);

let failed = false;
const lowHigh = Math.min(lowGain, highGain);
// Primary 2x acceptance contract. Other scales validated with a slightly lower
// bar: PSF must still help and mis-declared sigma must not regress; sensitivity
// % is reported rather than requiring half-oracle at every scale (4x on 6
// Kodak images measures +0.494 dB oracle, +0.292/+0.314 at sigma +/-0.15).
if (SCALE === 2) {
  if (!(gain >= 0.25)) { console.error("FAIL declared-sigma gain < 0.25 dB"); failed = true; }
  if (lowHigh < 0.5 * gain) {
    console.error("FAIL sigma sensitivity: both +/-0.15 sides must retain half the oracle gain");
    failed = true;
  }
} else {
  if (!(gain > 0.15)) { console.error("FAIL declared-sigma gain <= 0.15 dB at scale " + SCALE); failed = true; }
  if (lowHigh < 0.0) { console.error("FAIL sigma +/-0.15 negative gain at scale " + SCALE); failed = true; }
}
if (lowHigh < -0.02) {
  console.error("FAIL sigma +/-0.15 regression beyond 0.02 dB");
  failed = true;
}
if (worst < -0.05) { console.error("FAIL a image regressed more than 0.05 dB"); failed = true; }
process.exit(failed ? 1 : 0);
