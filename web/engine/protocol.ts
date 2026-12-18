// Validated worker replies. The message channel is a trust boundary between
// threads: a cast (`as TileReply`) would happily accept a reply from a previous
// run with a malformed payload, and that is exactly how protocol drift hides.
// These narrowers check shape before any pixel arithmetic touches it.

export type TileReply8 = {
  type: "tileDone";
  id: number;
  tileId: number;
  data: Uint8ClampedArray;
  validW: number;
  validH: number;
  vx0: number;
  vy0: number;
  vx1: number;
  vy1: number;
  residual: number;
};

export type TileReply16 = Omit<TileReply8, "type" | "data"> & {
  type: "tile16Done";
  data: Uint16Array;
};

export type SingleDone = {
  type: "done" | "done16";
  id: number;
  data: Uint8ClampedArray | Uint16Array;
  w: number;
  h: number;
  residual: number;
  ms: number;
};

export type WorkerError = { type: "error"; id: number; message: string };

function obj(msg: unknown): Record<string, unknown> | null {
  return typeof msg === "object" && msg !== null ? (msg as Record<string, unknown>) : null;
}
function int(v: unknown): v is number {
  return Number.isSafeInteger(v) && (v as number) >= 0;
}
function num(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

/** Validate the generic tile fields shared by 8-bit and 16-bit replies. */
function tile(msg: unknown, type: "tileDone" | "tile16Done", id: number) {
  const m = obj(msg);
  if (!m || m.type !== type || m.id !== id) return null;
  const tileId = m.tileId, validW = m.validW, validH = m.validH;
  const vx0 = m.vx0, vy0 = m.vy0, vx1 = m.vx1, vy1 = m.vy1, residual = m.residual;
  if (!int(tileId) || !int(validW) || !int(validH) || !int(vx0) || !int(vy0) ||
      !int(vx1) || !int(vy1) || !num(residual)) return null;
  if (vx1 < vx0 || vy1 < vy0 || validW === 0 || validH === 0) return null;
  return { tileId, validW, validH, vx0, vy0, vx1, vy1, residual };
}

export function asTileReply8(msg: unknown, id: number): TileReply8 | null {
  const m = obj(msg);
  const t = tile(m, "tileDone", id);
  if (!t || !(m?.data instanceof Uint8ClampedArray)) return null;
  const bytes = t.validW * t.validH * 4;
  if (!Number.isSafeInteger(bytes) || m.data.length < bytes) return null;
  return { type: "tileDone", id, ...t, data: m.data };
}

export function asTileReply16(msg: unknown, id: number): TileReply16 | null {
  const m = obj(msg);
  const t = tile(m, "tile16Done", id);
  if (!t || !(m?.data instanceof Uint16Array)) return null;
  const ch = m.data.length / (t.validW * t.validH);
  if (!Number.isSafeInteger(ch) || (ch !== 1 && ch !== 3 && ch !== 4)) return null;
  return { type: "tile16Done", id, ...t, data: m.data };
}

/** Single-image completion; also used to classify errors from this run. */
export function asSingleReply(msg: unknown, id: number): SingleDone | WorkerError | null {
  const m = obj(msg);
  if (!m || m.id !== id) return null;
  if (m.type === "error") {
    return typeof m.message === "string" ? { type: "error", id, message: m.message } : null;
  }
  if (m.type !== "done" && m.type !== "done16") return null;
  // The tag determines the payload type: done16 carries full-depth samples,
  // done carries RGBA8 bytes. Accepting the other constructor let a tag drift
  // one level deeper than the validator (a Uint16Array rendered as bytes).
  const data = m.data;
  if (m.type === "done16") {
    if (!(data instanceof Uint16Array)) return null;
  } else if (!(data instanceof Uint8ClampedArray)) {
    return null;
  }
  if (!int(m.w) || !int(m.h) || !num(m.residual) || !num(m.ms) || m.w === 0 || m.h === 0)
    return null;
  if (!Number.isSafeInteger(m.w * m.h)) return null;
  const ch = data.length / (m.w * m.h);
  if (!Number.isSafeInteger(ch)) return null;
  // The 8-bit worker always returns RGBA; the 16-bit lane preserves 1/3/4.
  if (m.type === "done" ? ch !== 4 : ch !== 1 && ch !== 3 && ch !== 4) return null;
  return { type: m.type, id, data, w: m.w, h: m.h, residual: m.residual, ms: m.ms };
}

// --- request envelopes -------------------------------------------------------
// One definition per message kind, shared by the worker handlers and the
// dispatch code that builds them. These used to live in the worker entry, which
// made every client import the worker module (and created a diff-client <->
// worker cycle).
import type { Scale } from "../domain/model";

export type DiffRequest = {
  type: "diff";
  id: number;
  input: Uint8ClampedArray;
  iw: number;
  ih: number;
  result: Uint8ClampedArray;
  rw: number;
  rh: number;
};

export type DiffReply = {
  id: number;
  data?: Uint8ClampedArray;
  error?: string;
};

export type RunMsg = {
  type: "run";
  id: number;
  pixels: Uint8ClampedArray<ArrayBuffer>;
  w: number;
  h: number;
  scale: Scale;
};

export type BurstMsg = {
  type: "burst";
  id: number;
  frames: Uint8ClampedArray<ArrayBuffer>[];
  w: number;
  h: number;
  scale: Scale;
};

export type Run16Msg = {
  type: "run16";
  id: number;
  samples: Uint16Array;
  w: number;
  h: number;
  ch: 1 | 3 | 4;
  scale: Scale;
};

export type RunNoisyMsg = {
  type: "runNoisy";
  id: number;
  pixels: Uint8ClampedArray<ArrayBuffer>;
  w: number;
  h: number;
  scale: Scale;
  eps: number;
};

/** Opt-in PSF-aware reconstruction; the studio declares the lens softness. */
export type RunPsfMsg = {
  type: "runPsf";
  id: number;
  pixels: Uint8ClampedArray<ArrayBuffer>;
  w: number;
  h: number;
  scale: Scale;
  sigma: number;
};

export type Tile16Msg = {
  type: "tile16";
  id: number;
  tileId: number;
  samples: Uint16Array;
  pw: number;
  ph: number;
  ch: 1 | 3 | 4;
  scale: Scale;
  ranges: Float64Array;
  vx0: number;
  vy0: number;
  vx1: number;
  vy1: number;
  px0: number;
  py0: number;
};

export type TileMsg = {
  type: "tile";
  id: number;
  tileId: number;
  pixels: Uint8ClampedArray<ArrayBuffer>;
  pw: number;
  ph: number;
  scale: Scale;
  ranges: Float64Array;
  vx0: number;
  vy0: number;
  vx1: number;
  vy1: number;
  px0: number;
  py0: number;
  /** Set for the noise-tolerant path; undefined uses the exact-sum entry. */
  eps?: number;
};

export type WorkerRequest =
  | RunMsg | Run16Msg | RunNoisyMsg | RunPsfMsg | BurstMsg | TileMsg | Tile16Msg | DiffRequest;
