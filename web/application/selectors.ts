// Derived view models for the workspace.
//
// Pure functions over the session state: components render these values and
// must not re-derive processing rules (8x availability, output dimensions,
// noise/PSF eligibility). Nothing here touches React or the DOM.
import type { Job, Scale, StudioImage, ExportFormat, Depth16Result } from "../domain/model";
import type { SessionOptions } from "./session";
import { ioForChannels, supportsEightX } from "../engine/memory";
import { verifyBlockSums, verifyBlockSums16 } from "../lib/verify";

/** Everything the workspace chrome renders. */
export interface StudioModel {
  fileName: string;
  scale: Scale;
  exportFormat: ExportFormat;
  exportQuality: number;
  jpegBg: "white" | "black";
  depth16: boolean;
  noiseIso: number | null;
  noiseOn: boolean;
  noisy: boolean;
  psfSigma?: number;
  softness: number;
  canSoftness: boolean;
  batchMode: boolean;
  inDims: string;
  outDims: string;
  canUse8: boolean;
  isBurst: boolean;
  canRun: boolean;
  working: boolean;
  done: boolean;
  canExport: boolean;
  resultScale: Scale | null;
  /** The guarantee, measured on the shown result; empty before a result. */
  guarantee: string;
}

export type WorkingJob = Exclude<Job, { kind: "idle" }>;

export function buildStudioModel(
  job: WorkingJob,
  input: StudioImage,
  options: SessionOptions,
  guarantee = "",
): StudioModel {
  const framesN = job.frames?.length ?? 1;
  const depth16Src = input.metadata?.depth16;
  const scale = options.scale;
  const done = job.kind === "done";
  return {
    fileName: job.name,
    scale,
    exportFormat: options.exportFormat,
    exportQuality: options.exportQuality,
    jpegBg: options.jpegBg,
    depth16: done && Boolean(job.depth16),
    noiseIso: framesN > 1 || depth16Src ? null : input.metadata?.iso ?? null,
    noiseOn: options.noiseOn,
    noisy: done && Boolean(job.noisyEps),
    psfSigma: done ? job.psfSigma : undefined,
    softness: options.softness,
    canSoftness: framesN === 1 && !depth16Src,
    batchMode: options.batchMode,
    inDims: `${input.w}×${input.h}`,
    outDims: done ? `${job.output.w}×${job.output.h}` : `${input.w * scale}×${input.h * scale}`,
    canUse8: supportsEightX(input.w, input.h, depth16Src ? ioForChannels(depth16Src.ch) : undefined),
    isBurst: framesN > 1,
    canRun: job.kind === "ready" || done || job.kind === "error",
    working: job.kind === "working",
    done,
    canExport: done,
    resultScale: done ? job.scale : null,
    guarantee,
  };
}

/**
 * The range guarantee, measured on the shown result, formatted for display.
 * Noise/PSF results deliberately waive exact sums; the readout then reports the
 * measured deviation instead of an "exact" claim that would be false.
 */
export function verifyResult(job: WorkingJob, input: StudioImage): string {
  if (job.kind !== "done") return "";
  const depth16Src = input.metadata?.depth16;
  if (job.depth16 && depth16Src) {
    const r = verifyBlockSums16(
      { data: job.depth16.samples, w: job.depth16.w, h: job.depth16.h },
      { data: depth16Src.samples, w: depth16Src.w, h: depth16Src.h, ch: depth16Src.ch },
      job.scale,
    );
    return r.exact
      ? `exact · ${r.blocks.toLocaleString()} blocks`
      : `${r.off.toLocaleString()}/${r.blocks.toLocaleString()} off · max ${r.maxDelta.toFixed(1)}`;
  }
  const r = verifyBlockSums(job.output, input, job.scale, 4);
  return job.noisyEps || job.psfSigma
    ? `${r.off.toLocaleString()}/${r.blocks.toLocaleString()} off · max ${r.maxDelta.toFixed(2)}`
    : r.exact
      ? `exact · ${r.blocks.toLocaleString()} blocks`
      : `${r.off.toLocaleString()}/${r.blocks.toLocaleString()} off · max ${r.maxDelta.toFixed(2)}`;
}

/** Batch results keep their own scale and full-depth samples. */
export interface DownloadRequest {
  name: string;
  output: StudioImage;
  depth16?: Depth16Result;
  scale: number;
}
