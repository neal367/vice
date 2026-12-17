#!/usr/bin/env node
// 16-bit path gate (ABI v6).
//
// Proves the thing the 8-bit path cannot do: carry detail finer than one 8-bit
// level. The synthetic truth is a full-range ramp plus a fine pattern of
// amplitude 180/65535 (0.7 of an 8-bit level). Downscaled to LR and rebuilt,
// the 16-bit path keeps that structure while the 8-bit path has already
// rounded it away at the input boundary.
//
// Scales 2, 3, 4 and 8 are all product-reachable; 4 and 8 stage 2->4 and
// 2->4->8. Every scale must keep exact 16-bit block sums and a forward
// residual under 1e-5, beat the 8-bit path at 2x by >1 dB, and beat it on
// every other scale by >0.5 dB (the preserve-sublevel detail path).
//
//   node tools/eval/check-16bit.mjs

import { psnr16 } from "./lib/metrics.mjs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WASM = path.join(HERE, "../../web/public/wasm/core.js");
const core = await (await import(pathToFileURL(WASM).href)).default();

if (core._vice_abi_version() !== 12) {
  console.error("ABI mismatch: got " + core._vice_abi_version() + ", want 12");
  process.exit(1);
}

// Divisible by 2, 3, 4 and 8 so every scale has an exact box-downsampled LR.
const N = 144;

function up8(lr, w, h, s) {
  const ow = w * s, oh = h * s;
  const a = core._malloc(lr.length), b = core._malloc(ow * oh);
  core.HEAPU8.set(lr, a);
  const rc = s === 8
    ? core._vice_upscale_progressive(a, w, h, 1, s, b)
    : core._vice_upscale(a, w, h, 1, s, b);
  if (rc !== 0) throw new Error("vice_upscale failed");
  const out = Uint8Array.from(core.HEAPU8.subarray(b, b + ow * oh));
  core._free(a); core._free(b);
  return out;
}

function up16(lr, w, h, s) {
  const ow = w * s, oh = h * s;
  const a = core._malloc(lr.length * 2), b = core._malloc(ow * oh * 2);
  core.HEAPU16.set(lr, a >> 1);
  const rc = core._vice_upscale_u16(a, w, h, 1, s, b);
  const out = Uint16Array.from(core.HEAPU16.subarray(b >> 1, (b >> 1) + ow * oh));
  core._free(a); core._free(b);
  if (rc !== 0) throw new Error("vice_upscale_u16 failed: " + rc);
  return out;
}

const truth = new Float64Array(N * N);
for (let y = 0; y < N; y++)
  for (let x = 0; x < N; x++) {
    const ramp = (x / (N - 1)) * 65535;
    const fine = 180 * Math.sin(x * 0.9) * Math.cos(y * 0.7);
    truth[y * N + x] = Math.max(0, Math.min(65535, Math.round(ramp + fine)));
  }

console.log("16-bit pipeline, sub-8-bit detail (amplitude 180/65535):");
console.log("  scale  8-bit dB  16-bit dB   gain    sums  residual");
let failed = false;
for (const S of [2, 3, 4, 8]) {
  const LW = N / S;
  const lr16 = new Uint16Array(LW * LW);
  for (let y = 0; y < LW; y++)
    for (let x = 0; x < LW; x++) {
      let acc = 0;
      for (let dy = 0; dy < S; dy++)
        for (let dx = 0; dx < S; dx++) acc += truth[(y * S + dy) * N + x * S + dx];
      lr16[y * LW + x] = Math.round(acc / (S * S));
    }
  const lr8 = new Uint8Array(LW * LW);
  for (let i = 0; i < LW * LW; i++) lr8[i] = Math.round(lr16[i] / 257);

  const out8 = up8(lr8, LW, LW, S);
  const out16 = up16(lr16, LW, LW, S);
  const residual = core._vice_last_residual();

  let sumErr = 0;
  for (let by = 0; by < LW; by++)
    for (let bx = 0; bx < LW; bx++) {
      let sum = 0;
      for (let dy = 0; dy < S; dy++)
        for (let dx = 0; dx < S; dx++) sum += out16[(by * S + dy) * LW * S + bx * S + dx];
      sumErr = Math.max(sumErr, Math.abs(sum - S * S * lr16[by * LW + bx]));
    }

  // Compare 8-bit output on the 16-bit grid it would land on (sample * 257).
  const p8 = psnr16(truth, Float64Array.from(out8, (v) => v * 257));
  const p16 = psnr16(truth, Float64Array.from(out16, (v) => v));
  const gain = p16 - p8;
  console.log(
    "  " + String(S).padEnd(6) + p8.toFixed(2).padStart(8) + "  " + p16.toFixed(2).padStart(8) +
    "  " + (gain >= 0 ? "+" : "") + gain.toFixed(2).padStart(6) + "  " +
    String(sumErr).padStart(5) + "  " + residual.toExponential(2),
  );

  if (sumErr !== 0) { console.error("  FAIL " + S + "x exact 16-bit block sums"); failed = true; }
  if (!(residual < 1e-5)) { console.error("  FAIL " + S + "x forward residual"); failed = true; }
  // Fine-structure gain is measured on every product scale. The 2x claim has
  // the strict >1 dB bar; larger scales must at least keep a >0.5 dB win.
  if (S === 2 && !(gain > 1.0)) {
    console.error("  FAIL 2x 16-bit path must beat the 8-bit path by >1 dB");
    failed = true;
  }
  if (S !== 2 && !(gain > 0.5)) {
    console.error("  FAIL " + S + "x 16-bit path must beat the 8-bit path by >0.5 dB");
    failed = true;
  }
}
process.exit(failed ? 1 : 0);
