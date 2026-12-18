// Corpus locations, baseline naming, and manifest verification for the eval
// benches.
//
// Kodak is the committed gate corpus (gitignored, downloaded manually). Its
// expected bytes/SHA-256 live in the tracked tools/eval/manifests/kodak.json so
// a stale local download fails loudly instead of looking like an engine
// regression. The standard SR sets are optional and gitignored; Set5/Set14
// have tracked held-out baselines, while larger sets stay report-only until
// promoted. fetch-sets.mjs writes their manifests next to the images.
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";

export const CORPORA = {
  kodak: { dir: "data/photos", label: "Kodak" },
  set5: { dir: "data/sets/Set5", label: "Set5" },
  set14: { dir: "data/sets/Set14", label: "Set14" },
  bsd100: { dir: "data/sets/BSD100", label: "BSD100" },
  urban100: { dir: "data/sets/Urban100", label: "Urban100" },
};

export function corpusDir(evalDir, name) {
  const c = CORPORA[name];
  if (!c) throw new Error("unknown corpus '" + name + "' (known: " + Object.keys(CORPORA).join(", ") + ")");
  return path.join(evalDir, c.dir);
}

/** Kodak keeps its historical filename; every other corpus gets its own file.
 *  A non-box degradation gets a tag (blur06, bicubic, …) and its own baseline,
 *  so adding blur cases never makes a box run report MISSING cases. */
export function baselinePath(evalDir, name, tag = "") {
  const file = name === "kodak" ? "photo-baselines" : `photo-baselines.${name}`;
  return path.join(evalDir, tag ? `${file}.${tag}.json` : `${file}.json`);
}

/** Sorted PNG basenames in a corpus directory. */
export function listCorpus(dir) {
  return fs.readdirSync(dir)
    .filter((f) => /\.png$/i.test(f) && !/^(README|manifest)/i.test(f))
    .sort();
}

/** Where the tracked or downloaded corpus manifest lives. */
export function manifestPath(evalDir, name) {
  if (!CORPORA[name]) throw new Error("unknown corpus '" + name + "'");
  return name === "kodak"
    ? path.join(evalDir, "manifests", "kodak.json")
    : path.join(corpusDir(evalDir, name), "manifest.json");
}

/**
 * Verify corpus files against their manifest (byte count + SHA-256).
 * `files` limits verification to the selected subset (for --limit runs); when
 * omitted, every manifest entry must also be present. Extra PNGs not listed in
 * the manifest are rejected so an ad-hoc replacement cannot slip through.
 */
export function verifyCorpus(evalDir, name, { files = null, allowMissing = false } = {}) {
  const dir = corpusDir(evalDir, name);
  const mpath = manifestPath(evalDir, name);
  if (!fs.existsSync(mpath)) {
    return { ok: false, checked: 0, errors: [`missing manifest ${path.relative(evalDir, mpath)}`], manifestPath: mpath };
  }
  let manifest;
  try {
    manifest = JSON.parse(fs.readFileSync(mpath, "utf8"));
  } catch (err) {
    return { ok: false, checked: 0, errors: [`unreadable manifest ${path.relative(evalDir, mpath)}: ${err.message}`], manifestPath: mpath };
  }
  const expected = new Map((manifest.files ?? []).map((e) => [e.file, e]));
  const present = files ?? (fs.existsSync(dir) ? listCorpus(dir) : []);
  const errors = [];
  for (const file of present) {
    const want = expected.get(file);
    if (!want) {
      errors.push(`${file}: not listed in ${path.relative(evalDir, mpath)}`);
      continue;
    }
    const fp = path.join(dir, file);
    const buf = fs.readFileSync(fp);
    const sha256 = crypto.createHash("sha256").update(buf).digest("hex");
    if ((want.bytes !== undefined && buf.length !== want.bytes) || sha256 !== want.sha256) {
      errors.push(
        `${file}: content mismatch (expected ${want.bytes ?? "?"} bytes sha256 ${String(want.sha256).slice(0, 12)}…, ` +
        `got ${buf.length} bytes sha256 ${sha256.slice(0, 12)}…)`,
      );
    }
  }
  if (!allowMissing) {
    for (const file of expected.keys()) {
      if (!present.includes(file)) errors.push(`${file}: missing from ${path.relative(evalDir, dir)}`);
    }
  }
  return { ok: errors.length === 0, checked: present.length, errors, manifestPath: mpath };
}
