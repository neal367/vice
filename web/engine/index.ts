// Public engine facade.
//
// This is the only module the application layer imports for processing. It
// owns the processing policy the UI must never make: which lane (whole vs
// tiled), which ABI route, and whether an opt-in mode applies to this input.
// The workers, tile scheduler, protocol and WASM bindings stay private behind
// it.
import type { Scale, StudioImage } from "../domain/model";
import type { Depth16Source } from "../domain/model";
import { ioForChannels, needsTiling, type IoShape } from "./memory";
import {
  runSingle,
  runTiled16,
  runTiled8,
  type LaneContext,
  type WorkerDone,
  type WorkerDone16,
} from "./execute";

export type { LaneContext, WorkerDone, WorkerDone16 };
export { spawnViceWorker } from "./worker-factory";
export { HALO, TILE, TILE_8, tileCount, tileSize } from "./tiling";
export {
  BURST_MAX_FRAMES,
  BURST_MAX_SIDE,
  PEAK_CAP_BYTES,
  WORKER_RECYCLE_BYTES,
  estimateBurstPeakBytes,
  estimatePeakBytes,
  supportsEightX,
  ioForChannels,
} from "./memory";

/** Everything the engine needs to know about one upscale intent. */
export interface UpscaleRequest {
  input: StudioImage;
  /** Full-depth source when the input came from a 16-bit PNG. */
  depth16?: Depth16Source;
  /** Frames for burst fusion; null for single-image work. */
  frames: StudioImage[] | null;
  scale: Scale;
  /** Requested noise tolerance (0 = off). */
  noisyEps?: number;
  /** Requested PSF softness in LR px (0 = off). */
  psfSigma?: number;
}

/** The resolved execution shape: lane, I/O bytes per pixel, applied modes. */
export interface UpscalePlan {
  route: "tiled16" | "tiled8" | "whole";
  io?: IoShape;
  /** Mode after the support rules were applied (0 = off). */
  noisyEps: number;
  psfSigma: number;
}

/**
 * Resolve one intent into an execution plan.
 *
 * The support rules live here, once:
 *  - noise tolerance: 8-bit, whole-image or tiled, never burst/16-bit;
 *  - PSF: 8-bit whole-image only, at 2/3/4/8x, mutually exclusive with noise;
 *  - 16-bit and 8-bit tiling are decided by the byte model, not a side cap.
 */
export function planUpscale(req: UpscaleRequest): UpscalePlan {
  const io = req.depth16 ? ioForChannels(req.depth16.ch) : undefined;
  const noisyEps = !req.depth16 && !req.frames && (req.noisyEps ?? 0) > 0 ? req.noisyEps! : 0;
  const psfSigma =
    !req.depth16 && !req.frames && !noisyEps && (req.psfSigma ?? 0) > 0 ? req.psfSigma! : 0;

  const { input, scale, frames } = req;
  let route: UpscalePlan["route"] = "whole";
  if (psfSigma > 0) {
    // PSF is whole-image only (no tiled PSF entry): never let the tiling
    // heuristic silently choose the exact-sum lane and drop the declared σ.
    route = "whole";
  } else if (req.depth16 && scale !== 8 && needsTiling(input.w, input.h, scale, io)) {
    route = "tiled16";
  } else if (!frames && !req.depth16 && !(scale === 8 && noisyEps) && needsTiling(input.w, input.h, scale)) {
    route = "tiled8";
  }
  return { route, io, noisyEps, psfSigma };
}

/** Run one planned upscale. The application layer only sees this call. */
export function executeUpscale(
  ctx: LaneContext,
  req: UpscaleRequest,
  plan: UpscalePlan,
  id: number,
): Promise<WorkerDone | WorkerDone16> {
  switch (plan.route) {
    case "tiled16":
      if (!req.depth16) throw new Error("engine plan selected 16-bit tiling without a 16-bit source");
      return runTiled16(ctx, req.depth16, req.input, req.scale, id, plan.io);
    case "tiled8":
      return runTiled8(ctx, req.input, req.scale, id, plan.noisyEps);
    case "whole":
      return runSingle(ctx, req.input, req.scale, id, req.frames, req.depth16, plan.noisyEps, plan.psfSigma);
  }
}
