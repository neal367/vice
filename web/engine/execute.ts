// Dispatch lanes: how one upscale job reaches the workers and comes back.
//
// Three lanes, one per execution shape:
//   - runTiled8 / runTiled16: inputs too large for the whole-image ceiling are
//     split into overlapping tiles and scheduled across the pool
//   - runSingle: bursts, 8x, 16-bit sources, small inputs, noisy runs
//
// Run one planned upscale. The application session owns job state and the
// worker lifecycle; nothing in them is React. Keeping the lanes here leaves
// application/session.ts to own state and the worker lifecycle.

import type { Scale, StudioImage } from "../domain/model";
import { maxTilingLanes, PEAK_CAP_BYTES, type IoShape } from "./memory";
import { HALO, TILE, tileSize, channelRanges8, channelRanges16 } from "./tiling";
import type { Depth16Source } from "../domain/model";
import {
  TileRun,
} from "./tile-runner";
import { asSingleReply, asTileReply8, asTileReply16 } from "./protocol";

export interface WorkerDone {
  type: "done";
  id: number;
  data: Uint8ClampedArray<ArrayBuffer>;
  w: number;
  h: number;
  residual: number;
  ms: number;
}

export interface WorkerDone16 {
  type: "done16";
  id: number;
  data: Uint16Array;
  w: number;
  h: number;
  residual: number;
  ms: number;
}

/** Worker factory: the pool owns spawning, the lanes only need replacements. */
export type SpawnWorker = () => Worker;

/** What a tiled lane needs from the hook that owns the pool and job state. */
export interface LaneContext {
  workersRef: { current: Worker[] };
  rejectRef: { current: ((e: Error) => void) | null };
  setProgress: (done: number, total: number) => void;
  spawnWorker: SpawnWorker;
}

interface TileJob8 {
  tileId: number;
  scale: Scale;
  bytesPerPixel: 4;
  pw: number;
  ph: number;
  vx0: number;
  vy0: number;
  vx1: number;
  vy1: number;
  px0: number;
  py0: number;
  // No pixel copy is stored: `post` builds the padded tile from the source at
  // send time. Materializing every tile up front held the whole image again
  // in main-thread memory; this holds at most one copy per in-flight lane.
}

export async function runTiled8(
  ctx: LaneContext,
  input: StudioImage,
  scale: Scale,
  id: number,
  noisyEps: number,
): Promise<WorkerDone> {
  const t0 = performance.now();
  const w = input.w;
  const h = input.h;
  const ow = w * scale;
  const oh = h * scale;
  const ranges = channelRanges8(input.data, 4);

  const jobs: TileJob8[] = [];
  let tileId = 0;
  const cell = tileSize(scale);
  for (let vy0 = 0; vy0 < h; vy0 += cell) {
    for (let vx0 = 0; vx0 < w; vx0 += cell) {
      const vx1 = Math.min(w, vx0 + cell);
      const vy1 = Math.min(h, vy0 + cell);
      const px0 = Math.max(0, vx0 - HALO);
      const py0 = Math.max(0, vy0 - HALO);
      const px1 = Math.min(w, vx1 + HALO);
      const py1 = Math.min(h, vy1 + HALO);
      const pw = px1 - px0;
      const ph = py1 - py0;
      jobs.push({ tileId: tileId++, scale, bytesPerPixel: 4, pw, ph, vx0, vy0, vx1, vy1, px0, py0 });
    }
  }

  const out = new Uint8ClampedArray(ow * oh * 4);
  let residual = 0;
  const run = new TileRun<TileJob8>({
    id,
    jobs,
    // Bound by the memory model first, then by the pool: tiles are concurrent,
    // so an unbounded lane count multiplies the per-tile peak by core count.
    lanes: Math.min(ctx.workersRef.current.length, maxTilingLanes(scale)),
    workerAt: (lane) => ctx.workersRef.current[lane % ctx.workersRef.current.length],
    replaceWorker: (_lane, dead) => {
      const idx = ctx.workersRef.current.indexOf(dead);
      let fresh: Worker;
      try {
        fresh = ctx.spawnWorker();
      } catch (e) {
        // Drop the dead slot so a later run cannot post into it, then let the
        // scheduler fail the run (a replacement that cannot be created is fatal).
        if (idx >= 0) ctx.workersRef.current.splice(idx, 1);
        throw e;
      }
      if (idx >= 0) ctx.workersRef.current[idx] = fresh;
      return fresh;
    },
    adapter: {
      post: (worker, job, runId) => {
        // Built here, not stored on the job: every attempt (including a retry
        // after worker death) sends a fresh copy of the real pixels.
        const pixels = new Uint8ClampedArray(job.pw * job.ph * 4);
        for (let y = 0; y < job.ph; y++) {
          const from = ((job.py0 + y) * w + job.px0) * 4;
          pixels.set(input.data.subarray(from, from + job.pw * 4), y * job.pw * 4);
        }
        worker.postMessage(
          {
            type: "tile",
            id: runId,
            tileId: job.tileId,
            pixels,
            pw: job.pw,
            ph: job.ph,
            scale,
            ranges,
            vx0: job.vx0,
            vy0: job.vy0,
            vx1: job.vx1,
            vy1: job.vy1,
            px0: job.px0,
            py0: job.py0,
            eps: noisyEps > 0 ? noisyEps : undefined,
          },
          { transfer: [pixels.buffer] },
        );
      },
      parse: (msg) => asTileReply8(msg, id),
    },
    onRegisterReject: (reject) => {
      ctx.rejectRef.current = reject;
    },
    onProgress: (done, total) =>
      ctx.setProgress(done, total),
    onReply: (reply) => {
      const validW = reply.validW;
      const len = validW * 4;
      for (let y = 0; y < reply.validH; y++) {
        const dst = ((reply.vy0 * scale + y) * ow + reply.vx0 * scale) * 4;
        out.set(reply.data.subarray(y * len, y * len + len) as Uint8ClampedArray, dst);
      }
      residual = Math.max(residual, reply.residual);
    },
  });
  try {
    await run.run();
  } finally {
    // On failure the TileRun's reject closure (and through it `out`) would
    // otherwise stay reachable from the hook for the rest of the tab.
    ctx.rejectRef.current = null;
  }
  return { type: "done", id, data: out as Uint8ClampedArray<ArrayBuffer>, w: ow, h: oh, residual, ms: performance.now() - t0 };
}

export interface TileJob16 {
  tileId: number;
  scale: Scale;
  bytesPerPixel: 1 | 3 | 4;
  pw: number;
  ph: number;
  vx0: number;
  vy0: number;
  vx1: number;
  vy1: number;
  px0: number;
  py0: number;
  ranges: Float64Array;
  // Like TileJob8: the padded copy is built at send time, never stored.
}

export async function runTiled16(
  ctx: LaneContext,
  depth16: Depth16Source,
  input: StudioImage,
  scale: Scale,
  id: number,
  io?: IoShape,
): Promise<WorkerDone16> {
  const t0 = performance.now();
  const w = input.w;
  const h = input.h;
  const ow = w * scale;
  const oh = h * scale;
  // The tiled 16-bit entry takes ch = 1 | 3 | 4 (same surface as the whole
  // image entry), so grayscale tiles too.
  const ch = depth16.ch;
  const ranges = channelRanges16(depth16.samples, ch);

  const jobs: TileJob16[] = [];
  let tileId = 0;
  for (let vy0 = 0; vy0 < h; vy0 += TILE) {
    for (let vx0 = 0; vx0 < w; vx0 += TILE) {
      const vx1 = Math.min(w, vx0 + TILE);
      const vy1 = Math.min(h, vy0 + TILE);
      const px0 = Math.max(0, vx0 - HALO);
      const py0 = Math.max(0, vy0 - HALO);
      const px1 = Math.min(w, vx1 + HALO);
      const py1 = Math.min(h, vy1 + HALO);
      const pw = px1 - px0;
      const ph = py1 - py0;
      jobs.push({ tileId: tileId++, scale, bytesPerPixel: ch, pw, ph, vx0, vy0, vx1, vy1, px0, py0, ranges });
    }
  }

  const out = new Uint16Array(ow * oh * ch);
  let residual = 0;
  const run = new TileRun<TileJob16>({
    id,
    jobs,
    // Bound by the memory model first, then by the pool: tiles are concurrent,
    // so an unbounded lane count multiplies the per-tile peak by core count.
    // The 16-bit lane charges its own I/O shape (samples + RGBA preview).
    lanes: Math.min(ctx.workersRef.current.length, maxTilingLanes(scale, PEAK_CAP_BYTES, io)),
    workerAt: (lane) => ctx.workersRef.current[lane % ctx.workersRef.current.length],
    replaceWorker: (_lane, dead) => {
      const idx = ctx.workersRef.current.indexOf(dead);
      let fresh: Worker;
      try {
        fresh = ctx.spawnWorker();
      } catch (e) {
        if (idx >= 0) ctx.workersRef.current.splice(idx, 1);
        throw e;
      }
      if (idx >= 0) ctx.workersRef.current[idx] = fresh;
      return fresh;
    },
    adapter: {
      post: (worker, job, runId) => {
        // Fresh copy per attempt (see the 8-bit lane): the source samples stay
        // intact and only in-flight tiles occupy memory.
        const samples = new Uint16Array(job.pw * job.ph * ch);
        for (let y = 0; y < job.ph; y++) {
          const from = ((job.py0 + y) * w + job.px0) * ch;
          samples.set(depth16.samples.subarray(from, from + job.pw * ch), y * job.pw * ch);
        }
        worker.postMessage(
          {
            type: "tile16",
            id: runId,
            tileId: job.tileId,
            samples,
            pw: job.pw,
            ph: job.ph,
            ch,
            scale,
            ranges: job.ranges,
            vx0: job.vx0,
            vy0: job.vy0,
            vx1: job.vx1,
            vy1: job.vy1,
            px0: job.px0,
            py0: job.py0,
          },
          { transfer: [samples.buffer] },
        );
      },
      parse: (msg) => asTileReply16(msg, id),
    },
    onRegisterReject: (reject) => {
      ctx.rejectRef.current = reject;
    },
    onProgress: (done, total) =>
      ctx.setProgress(done, total),
    onReply: (reply) => {
      const row = reply.validW * ch;
      for (let y = 0; y < reply.validH; y++) {
        out.set(
          reply.data.subarray(y * row, y * row + row) as Uint16Array,
          ((reply.vy0 * scale + y) * ow + reply.vx0 * scale) * ch,
        );
      }
      residual = Math.max(residual, reply.residual);
    },
  });
  try {
    await run.run();
  } finally {
    ctx.rejectRef.current = null;
  }
  return {
    type: "done16",
    id,
    data: out,
    w: ow,
    h: oh,
    residual,
    ms: performance.now() - t0,
  };
}

/** Whole-image dispatch: burst, 8x, small 8-bit, and 16-bit sources. */
export async function runSingle(
  ctx: LaneContext,
  input: StudioImage,
  scale: Scale,
  id: number,
  frames: StudioImage[] | null,
  depth16: Depth16Source | undefined,
  noisyEps: number,
  psfSigma: number,
): Promise<WorkerDone | WorkerDone16> {
  const worker = ctx.workersRef.current[0];
  return new Promise((resolve, reject) => {
    let settled = false;
    /** Replace a worker that errored or wedged, so the pool cannot reuse it. */
    const replaceWorker = () => {
      const idx = ctx.workersRef.current.indexOf(worker);
      let fresh: Worker | null = null;
      try {
        fresh = ctx.spawnWorker();
      } catch {
        // No replacement available: drop the dead slot and let the caller fail
        // the job. Never throw out of a timer/error callback before fail().
      }
      if (idx >= 0) {
        if (fresh) ctx.workersRef.current[idx] = fresh;
        else ctx.workersRef.current.splice(idx, 1);
      }
      worker.terminate();
    };
    const cleanup = () => {
      worker.removeEventListener("message", onMsg);
      worker.removeEventListener("error", onErr);
      clearTimeout(timer);
      // Only clear the slot if it is still this run's: a cancelled run's timer
      // fires later and used to null out the NEXT run's reject function.
      if (ctx.rejectRef.current === fail) ctx.rejectRef.current = null;
    };
    /** Settle from outside (cancel/unmount) or from a failure, with cleanup. */
    const fail = (e: Error) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(e);
    };
    const succeed = (v: WorkerDone | WorkerDone16) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(v);
    };
    const onMsg = (ev: MessageEvent) => {
      if (settled) return;
      const reply = asSingleReply(ev.data, id);
      if (!reply) return;
      if (reply.type === "error") fail(new Error(reply.message));
      else succeed(reply as WorkerDone | WorkerDone16);
    };
    const onErr = (ev: ErrorEvent) => {
      if (settled) return;
      replaceWorker();
      fail(new Error(ev.message || "Worker error during upscale"));
    };
    worker.addEventListener("message", onMsg);
    worker.addEventListener("error", onErr);
    // cancel()/unmount call this: it must also run cleanup, or the timer and
    // the closures it captures outlive the job.
    ctx.rejectRef.current = fail;
    // No partial progress flows from this path, so a wedged worker is otherwise
    // indistinguishable from a long legitimate run. Budget by output size and
    // (for bursts) per-frame fusion work; expiry replaces the worker and
    // rejects, instead of leaving a wedged instance at the head of the pool.
    const inPixels = input.w * input.h;
    const outPixels = inPixels * scale * scale;
    const budgetMs = 30_000 + ((outPixels + 2 * inPixels * (frames?.length ?? 1)) / 1000) * 12;
    const timer = setTimeout(() => {
      if (settled) return;
      replaceWorker();
      fail(new Error("This run exceeded its compute budget — try a smaller output or fewer burst frames."));
    }, budgetMs);

    if (frames && frames.length > 1) {
      const copies = frames.map((fr) => new Uint8ClampedArray(fr.data));
      worker.postMessage(
        { type: "burst", id, frames: copies, w: input.w, h: input.h, scale },
        { transfer: copies.map((c) => c.buffer) },
      );
    } else if (depth16) {
      // Copy before transferring: the registry must survive a re-run at another
      // scale, and postMessage would detach the original buffer.
      const copy = new Uint16Array(depth16.samples);
      worker.postMessage(
        { type: "run16", id, samples: copy, w: input.w, h: input.h, ch: depth16.ch, scale },
        { transfer: [copy.buffer] },
      );
    } else if (noisyEps > 0) {
      const copy = new Uint8ClampedArray(input.data);
      worker.postMessage(
        { type: "runNoisy", id, pixels: copy, w: input.w, h: input.h, scale, eps: noisyEps },
        { transfer: [copy.buffer] },
      );
    } else if (psfSigma > 0) {
      // Declared softness only; the engine waives exact sums on this path.
      const copy = new Uint8ClampedArray(input.data);
      worker.postMessage(
        {
          type: "runPsf", id, pixels: copy, w: input.w, h: input.h,
          scale, sigma: psfSigma,
        },
        { transfer: [copy.buffer] },
      );
    } else {
      const copy = new Uint8ClampedArray(input.data);
      worker.postMessage(
        { type: "run", id, pixels: copy, w: input.w, h: input.h, scale },
        { transfer: [copy.buffer] },
      );
    }
  });
}