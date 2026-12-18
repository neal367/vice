#!/usr/bin/env node
// Verify downloaded eval corpora against their manifests (bytes + SHA-256).
//
//   node tools/eval/verify-corpus.mjs                    # Kodak + any fetched sets
//   node tools/eval/verify-corpus.mjs --corpus kodak,set5
//
// Missing optional datasets are skipped; present datasets must match exactly.
import path from "node:path";
import { fileURLToPath } from "node:url";
import { CORPORA, corpusDir, verifyCorpus } from "./lib/corpus.mjs";
import fs from "node:fs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = argv.indexOf(name);
  return i >= 0 ? (argv[i + 1] ?? fallback) : fallback;
};
const names = String(arg("--corpus", "kodak,set5,set14,bsd100,urban100"))
  .split(",").map((s) => s.trim()).filter(Boolean);

let failed = false;
let checked = 0;
for (const name of names) {
  if (!(name in CORPORA)) {
    console.error(`unknown corpus '${name}' (known: ${Object.keys(CORPORA).join(", ")})`);
    failed = true;
    continue;
  }
  const dir = corpusDir(HERE, name);
  if (!fs.existsSync(dir)) {
    console.log(`corpus skipped: ${name} (not downloaded)`);
    continue;
  }
  const res = verifyCorpus(HERE, name);
  if (!res.ok) {
    failed = true;
    console.error(`corpus verification failed: ${name}`);
    for (const err of res.errors) console.error("  " + err);
    if (name === "kodak") console.error("  Re-download the canonical r0k.us Kodak files (see tools/eval/README.md).");
    else console.error(`  Re-download with: node tools/eval/fetch-sets.mjs --sets ${name}`);
  } else {
    checked += res.checked;
    console.log(`corpus verified: ${name} (${res.checked} files)`);
  }
}
console.log(failed ? "CORPUS VERIFICATION FAILED" : `CORPUS VERIFICATION PASS (${checked} files)`);
process.exit(failed ? 1 : 0);
