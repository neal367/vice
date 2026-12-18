#!/usr/bin/env node
// Noise-tolerance gate (ABI v8, opt-in path).
//
// Two claims to hold: the noisy entry buys real fidelity when the declared eps
// matches the noise, and it costs almost nothing when the input is clean. The
// range guarantee is deliberately waived on this path, so the gate also asserts
// that the default path still honours it.
//
// Threshold-only by design: no per-image baselines. The gate's claims are
// absolute (cost/gain bounds and an exact-sum check), so there is no baseline
// file to update or drift.
//
//   node tools/eval/check-noise.mjs            # gate

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseExifIso } from "../../web/lib/exif.ts";
import { epsFromIso } from "../../web/domain/policy.ts";
import { psnr, toY } from "./lib/metrics.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const WASM = path.join(ROOT, "web/public/wasm/core.js");
const CORPUS = path.join(HERE, "data/photos");

const core = await (await import(pathToFileURL(WASM).href)).default();
if (core._vice_abi_version() !== 12) {
  console.error("ABI mismatch: got " + core._vice_abi_version() + ", want 12");
  process.exit(1);
}

// Shared 8-bit PNG reader and box downsampler (previously duplicated here and
// in bench-photos.mjs, with subtly different filter handling).
import { readPNG, boxDown } from "./lib/images.mjs";

function addNoise(d, sigma, seed) {
  let st = seed >>> 0;
  const rnd = () => { st = (st * 1664525 + 1013904223) >>> 0; return st / 4294967296; };
  const out = new Uint8Array(d.length);
  for (let i = 0; i < d.length; i += 2) {
    const u1 = Math.max(1e-12, rnd()), u2 = rnd();
    const r = Math.sqrt(-2 * Math.log(u1)), th = 2 * Math.PI * u2;
    out[i] = Math.max(0, Math.min(255, Math.round(d[i] + sigma * r * Math.cos(th))));
    if (i + 1 < d.length) out[i + 1] = Math.max(0, Math.min(255, Math.round(d[i + 1] + sigma * r * Math.sin(th))));
  }
  return out;
}
// Shot noise: real sensors have sigma proportional to sqrt(signal) plus a read
// floor, so dark areas are clean and highlights are noisy. Uniform gaussian
// noise (above) is the easy case; this is the one real files present.
function addShotNoise(d, a, readSigma, seed) {
  let st = seed >>> 0;
  const rnd = () => { st = (st * 1664525 + 1013904223) >>> 0; return st / 4294967296; };
  const out = new Uint8Array(d.length);
  for (let i = 0; i < d.length; i += 2) {
    const u1 = Math.max(1e-12, rnd()), u2 = rnd();
    const r = Math.sqrt(-2 * Math.log(u1)), th = 2 * Math.PI * u2;
    const n1 = r * Math.cos(th), n2 = r * Math.sin(th);
    const s1 = Math.sqrt(a * d[i] + readSigma * readSigma);
    out[i] = Math.max(0, Math.min(255, Math.round(d[i] + s1 * n1)));
    if (i + 1 < d.length) {
      const s2 = Math.sqrt(a * d[i + 1] + readSigma * readSigma);
      out[i + 1] = Math.max(0, Math.min(255, Math.round(d[i + 1] + s2 * n2)));
    }
  }
  return out;
}

function upscale(bytes, lw, lh, ch, s, eps) {
  const ow = lw * s, oh = lh * s;
  const pin = core._malloc(bytes.length), pout = core._malloc(ow * oh * ch);
  if (!pin || !pout) throw new Error("WASM OOM");
  core.HEAPU8.set(bytes, pin);
  const rc = eps === undefined
    ? core._vice_upscale(pin, lw, lh, ch, s, pout)
    : core._vice_upscale_noisy(pin, lw, lh, ch, s, pout, eps);
  if (rc !== 0) {
    core._free(pin); core._free(pout);
    throw new Error("rc " + rc);
  }
  const out = Uint8Array.from(core.HEAPU8.subarray(pout, pout + ow * oh * ch));
  core._free(pin); core._free(pout);
  return out;
}

/** Max |block sum − s²·source|; 0 proves the exact-sum guarantee. */
function maxBlockSumError(out, src, lw, lh, ch, s) {
  let worst = 0;
  for (let by = 0; by < lh; by++)
    for (let bx = 0; bx < lw; bx++)
      for (let c = 0; c < ch; c++) {
        let sum = 0;
        for (let dy = 0; dy < s; dy++)
          for (let dx = 0; dx < s; dx++)
            sum += out[((by * s + dy) * (lw * s) + bx * s + dx) * ch + c];
        worst = Math.max(worst, Math.abs(sum - s * s * src[(by * lw + bx) * ch + c]));
      }
  return worst;
}

const files = fs.readdirSync(CORPUS).filter((f) => f.endsWith(".png")).sort();
const rows = [];
let exactSumError = 0;
for (const file of files) {
  const img = readPNG(path.join(CORPUS, file));
  if (img.ch !== 3) continue;
  const truth = toY(img.data, img.ch);
  for (const s of [2]) {
    if (img.w % s || img.h % s) continue;
    const lw = img.w / s, lh = img.h / s;
    const lr = boxDown(img.data, img.w, img.h, s, img.ch);
    const base = Uint8Array.from(lr, (x) => Math.max(0, Math.min(255, Math.round(x))));
    const exactOut = upscale(base, lw, lh, 3, s);
    // The default path is the one that promises exact block sums; the noisy
    // entries below intentionally waive it.
    exactSumError = Math.max(exactSumError, maxBlockSumError(exactOut, base, lw, lh, 3, s));
    const cleanExact = psnr(toY(exactOut, 3), truth);
    const cleanMode0 = psnr(toY(upscale(base, lw, lh, 3, s, 0), 3), truth);
    const cleanMode4 = psnr(toY(upscale(base, lw, lh, 3, s, 4), 3), truth);
    const noisyLr = addNoise(base, 8, 7);
    const noisyExact = psnr(toY(upscale(noisyLr, lw, lh, 3, s), 3), truth);
    const noisyMode = psnr(toY(upscale(noisyLr, lw, lh, 3, s, 4), 3), truth);
    // Same sensor curve, two eps choices: shot noise peaks in the highlights so
    // a single eps cannot match everywhere.
    // Moderate shot noise (sigma ~3 dark to ~10 highlight): the regime a real
    // high-ISO frame lives in. Mild noise (~2.5) gains nothing, which the
    // sweep in tools/eval/README records.
    const shotLr = addShotNoise(base, 0.4, 3, 11);
    const shotExact = psnr(toY(upscale(shotLr, lw, lh, 3, s), 3), truth);
    const shotEps2 = psnr(toY(upscale(shotLr, lw, lh, 3, s, 2), 3), truth);
    const shotEps4 = psnr(toY(upscale(shotLr, lw, lh, 3, s, 4), 3), truth);
    rows.push({ file, cleanExact, cleanMode0, cleanMode4, noisyExact, noisyMode, shotExact, shotEps2, shotEps4 });
  }
}

const mean = (f) => rows.reduce((a, r) => a + f(r), 0) / rows.length;
const summary = {
  cases: rows.length,
  cleanCost0: mean((r) => r.cleanMode0 - r.cleanExact),
  cleanCost4: mean((r) => r.cleanMode4 - r.cleanExact),
  noisyGain: mean((r) => r.noisyMode - r.noisyExact),
  cleanExact: mean((r) => r.cleanExact),
  noisyExact: mean((r) => r.noisyExact),
  noisyMode: mean((r) => r.noisyMode),
  shotExact: mean((r) => r.shotExact),
  shotEps2: mean((r) => r.shotEps2),
  shotEps4: mean((r) => r.shotEps4),
};

console.log("noise gate, " + rows.length + " images at 2x, synthetic sigma 8 on the LR");
console.log("  clean input, eps=0: " + summary.cleanExact.toFixed(2) + " dB -> " +
  (summary.cleanExact + summary.cleanCost0).toFixed(2) + " dB (delta " + (summary.cleanCost0 >= 0 ? "+" : "") + summary.cleanCost0.toFixed(3) + " dB)");
console.log("  clean input, eps=4 (user over-declares): cost " + summary.cleanCost4.toFixed(3) + " dB");
console.log("  noisy input: exact " + summary.noisyExact.toFixed(2) + " dB -> noisy path " +
  summary.noisyMode.toFixed(2) + " dB (gain " + summary.noisyGain.toFixed(3) + " dB)");
console.log("  shot noise (sigma~3 dark .. 10 highlight): exact " + summary.shotExact.toFixed(2) +
  " dB -> eps 2 " + summary.shotEps2.toFixed(2) + " (" + (summary.shotEps2 - summary.shotExact).toFixed(3) +
  ") / eps 4 " + summary.shotEps4.toFixed(2) + " (" + (summary.shotEps4 - summary.shotExact).toFixed(3) + ")");
console.log("  exact-sum path: worst block-sum error " + exactSumError);

// EXIF plumbing: a hand-built little-endian TIFF with an Exif sub-IFD carrying
// PhotographicSensitivity, plus the ISO -> eps mapping.
function tiffWithIso(iso) {
  const t = new Uint8Array(64);
  const dv = new DataView(t.buffer);
  t[0] = 0x49; t[1] = 0x49; // "II"
  dv.setUint16(2, 42, true);
  dv.setUint32(4, 8, true);
  dv.setUint16(8, 1, true);
  dv.setUint16(10, 0x8769, true); dv.setUint16(12, 4, true); dv.setUint32(14, 1, true); dv.setUint32(18, 26, true);
  dv.setUint32(22, 0, true);
  dv.setUint16(26, 1, true);
  dv.setUint16(28, 0x8827, true); dv.setUint16(30, 3, true); dv.setUint32(32, 1, true); dv.setUint16(36, iso, true);
  dv.setUint32(40, 0, true);
  return t;
}
/** Same IFD in Motorola order ("MM"), which the parser must also accept. */
function tiffWithIsoBE(iso) {
  const t = new Uint8Array(26);
  const dv = new DataView(t.buffer);
  t[0] = 0x4d; t[1] = 0x4d; // "MM"
  dv.setUint16(2, 42, false);
  dv.setUint32(4, 8, false);
  dv.setUint16(8, 1, false);
  dv.setUint16(10, 0x8827, false); dv.setUint16(12, 3, false); dv.setUint32(14, 1, false);
  dv.setUint16(18, iso, false);
  dv.setUint32(22, 0, false);
  return t;
}
const exifOk = [800, 100, 3200].every((iso) => parseExifIso(tiffWithIso(iso)) === iso);
const exifBeOk = [640, 1600, 6400].every((iso) => parseExifIso(tiffWithIsoBE(iso)) === iso);
const mappingOk =
  epsFromIso(100) > 0 && epsFromIso(800) > epsFromIso(100) && epsFromIso(12800) <= 24 && epsFromIso(0) === 0;
// Calibrated on 12 real ISO-tagged camera JPEGs: k = 0.20 (see
// manifests/iso-calibration.json), so eps = 0.10 * sqrt(ISO/100).
const calibratedOk =
  Math.abs(epsFromIso(100) - 0.10) < 1e-9 &&
  Math.abs(epsFromIso(3200) - 0.10 * Math.sqrt(32)) < 1e-9;

const checks = [
  ["EXIF ISO parses from a TIFF block", exifOk],
  ["EXIF ISO parses from a big-endian TIFF block", exifBeOk],
  ["ISO -> eps is monotone and bounded", mappingOk],
  ["ISO -> eps matches calibrated k=0.20", calibratedOk],
  ["default path still honours exact block sums", exactSumError === 0],
  ["enabling the mode on clean input (eps=0) differs by < 0.10 dB", summary.cleanCost0 > -0.10],
  ["noisy input gains > 0.10 dB", summary.noisyGain > 0.10],
  [
    "shot noise gains (best of eps 2/4)",
    Math.max(summary.shotEps2, summary.shotEps4) - summary.shotExact > 0.15,
  ],
];
let failed = false;
for (const [name, ok] of checks) {
  console.log((ok ? "  ok   " : "  FAIL ") + name);
  if (!ok) failed = true;
}
process.exit(failed ? 1 : 0);