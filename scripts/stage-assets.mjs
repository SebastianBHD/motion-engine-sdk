#!/usr/bin/env node
/**
 * Builds dist/assets/ — every file the engine fetches at runtime — deterministically (SDK build time only; consumers
 * never download anything at install). The layout is the contract of src/engine/assets.ts (ASSET_PATHS).
 *
 *   mediapipe/wasm/*            @mediapipe/tasks-vision (exact installed version; the JS API must match)
 *   mediapipe/models/*.task     MediaPipe landmarker models, downloaded once into .cache/ and verified by SHA-256
 *   onnxruntime/*               onnxruntime-web WASM build (loader + single-threaded SIMD runtime)
 *   models/**                   the frozen production ONNX models + metadata (verified by SHA-256)
 *   workers/*.worker.mjs        inference workers
 *   manifest.json               every file with size and SHA-256 (used by copy-assets)
 */
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { copyFile, mkdir, readFile, readdir, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const out = path.join(root, "dist/assets");
const cache = path.join(root, ".cache/mediapipe");

const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");
const fail = (msg) => { console.error(`[stage-assets] ${msg}`); process.exit(1); };

/** The tracking models the application ran with. Pinned by content, not by URL. */
const MEDIAPIPE_MODELS = {
  "pose_landmarker_full.task": {
    url: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    sha256: "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
  },
  "pose_landmarker_lite.task": {
    url: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    sha256: "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
  },
  "hand_landmarker.task": {
    url: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    sha256: "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
  },
};

/** The frozen production models. Staging refuses anything else. */
const PRODUCTION_MODELS = {
  "body-actions-v1/body_action_lstm_v1.onnx": "179fba8015c9d6fef20c8e028160ab81428b33f04445d9eca365d7badf82a697",
  "body-actions-v1/body_action_lstm_v1.metadata.json": "56a3843790d6c53604a1e49470d9c59df55fc5bdba6c42abb01016b22fd1152e",
  "hand-gestures/hand_gesture_mlp_v2.1.onnx": "ad9ddcb47d46764ace8e5a147c9951a4b85a7f0ccb8259f40e4408ffc6ca1416",
  "hand-gestures/hand_gesture_mlp_v2.1.metadata.json": "5ea712ee122ea8969b0f0638d1c0c2306af1d580f368e2515aee8a0bc44ffb16",
};

const MEDIAPIPE_WASM = [
  "vision_wasm_internal.js", "vision_wasm_internal.wasm",
  "vision_wasm_module_internal.js", "vision_wasm_module_internal.wasm",
  "vision_wasm_nosimd_internal.js", "vision_wasm_nosimd_internal.wasm",
];
const ORT_FILES = ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];
const WORKERS = ["body-action.worker.mjs", "hand-gesture.worker.mjs"];

async function cachedModel(name, { url, sha256: expected }) {
  const file = path.join(cache, name);
  if (existsSync(file) && sha256(await readFile(file)) === expected) return file;
  console.log(`[stage-assets] downloading ${name}`);
  const res = await fetch(url);
  if (!res.ok) fail(`download failed for ${name}: HTTP ${res.status} ${url}`);
  const buf = Buffer.from(await res.arrayBuffer());
  const actual = sha256(buf);
  if (actual !== expected) fail(`${name}: SHA-256 ${actual} ≠ pinned ${expected} (${url} changed — do not ship an unverified tracking model)`);
  await mkdir(cache, { recursive: true });
  await writeFile(file, buf);
  return file;
}

async function put(src, rel) {
  if (!existsSync(src)) fail(`missing source ${path.relative(root, src)}`);
  const dst = path.join(out, rel);
  await mkdir(path.dirname(dst), { recursive: true });
  await copyFile(src, dst);
}

await rm(out, { recursive: true, force: true });

const mpWasm = path.join(root, "node_modules/@mediapipe/tasks-vision/wasm");
for (const f of MEDIAPIPE_WASM) await put(path.join(mpWasm, f), `mediapipe/wasm/${f}`);
for (const [name, pin] of Object.entries(MEDIAPIPE_MODELS)) await put(await cachedModel(name, pin), `mediapipe/models/${name}`);

const ortDist = path.join(root, "node_modules/onnxruntime-web/dist");
for (const f of ORT_FILES) await put(path.join(ortDist, f), `onnxruntime/${f}`);

for (const [rel, expected] of Object.entries(PRODUCTION_MODELS)) {
  const src = path.join(root, "assets/models", rel);
  const actual = sha256(await readFile(src));
  if (actual !== expected) fail(`production model ${rel} changed: ${actual} ≠ ${expected}`);
  await put(src, `models/${rel}`);
}
for (const f of WORKERS) await put(path.join(root, "workers", f), `workers/${f}`);

// manifest.json: sorted, so identical inputs give a byte-identical manifest.
const files = [];
const walk = async (dir) => {
  for (const name of (await readdir(dir)).sort()) {
    const full = path.join(dir, name);
    if ((await stat(full)).isDirectory()) await walk(full);
    else files.push(full);
  }
};
await walk(out);
const pkg = JSON.parse(await readFile(path.join(root, "package.json"), "utf8"));
const manifest = {
  name: pkg.name,
  version: pkg.version,
  files: await Promise.all(files.map(async (f) => {
    const buf = await readFile(f);
    return { path: path.relative(out, f).split(path.sep).join("/"), bytes: buf.length, sha256: sha256(buf) };
  })),
};
await writeFile(path.join(out, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
const total = manifest.files.reduce((s, f) => s + f.bytes, 0);
console.log(`[stage-assets] ${manifest.files.length} files, ${(total / 1048576).toFixed(1)} MB → dist/assets`);
