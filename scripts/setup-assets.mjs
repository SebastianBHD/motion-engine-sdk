#!/usr/bin/env node
/**
 * Prepares the static assets the app serves locally (nothing is fetched from a
 * CDN at runtime, and no webcam data ever leaves the browser):
 *
 *   public/mediapipe/wasm/*          copied from node_modules/@mediapipe/tasks-vision
 *   public/mediapipe/models/*.task   downloaded once from Google's model bucket
 *   public/models/characters/*       rigged humanoid characters, animation clips removed
 *
 * Idempotent: existing files are kept. Run with --force to refresh.
 */
import { copyFile, mkdir, readdir, stat, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const force = process.argv.includes("--force");

const MODELS = {
  "pose_landmarker_full.task":
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
  "pose_landmarker_lite.task":
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
  "hand_landmarker.task":
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
};

/**
 * Rigged characters (all with finger bones). Licenses/credits are listed in
 * src/puppet/characters/characters.ts and the README.
 */
const THREE_MODELS = "https://raw.githubusercontent.com/mrdoob/three.js/r186/examples/models/gltf";
const CHARACTERS = {
  "xbot.glb": `${THREE_MODELS}/Xbot.glb`,
  "michelle.glb": `${THREE_MODELS}/Michelle.glb`,
  "readyplayerme.glb": `${THREE_MODELS}/readyplayer.me.glb`,
  "seed-san.vrm": "https://raw.githubusercontent.com/vrm-c/vrm-specification/master/samples/Seed-san/vrm/Seed-san.vrm",
  "vrm-sample.vrm":
    "https://raw.githubusercontent.com/pixiv/three-vrm/dev/packages/three-vrm/examples/models/VRM1_Constraint_Twist_Sample.vrm",
};

async function copyWasm() {
  const src = path.join(root, "node_modules/@mediapipe/tasks-vision/wasm");
  const dst = path.join(root, "public/mediapipe/wasm");
  await mkdir(dst, { recursive: true });
  for (const file of await readdir(src)) {
    await copyFile(path.join(src, file), path.join(dst, file));
  }
  console.log(`[assets] wasm copied → public/mediapipe/wasm`);
}

async function download(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  return Buffer.from(await res.arrayBuffer());
}

async function fetchModels() {
  const dir = path.join(root, "public/mediapipe/models");
  await mkdir(dir, { recursive: true });
  for (const [name, url] of Object.entries(MODELS)) {
    const target = path.join(dir, name);
    if (!force && existsSync(target) && (await stat(target)).size > 0) continue;
    await writeFile(target, await download(url));
    console.log(`[assets] model downloaded → ${name}`);
  }
}

/** Rewrites a GLB without its `animations` array (the clips are never used). */
function stripAnimations(glb) {
  const jsonLength = glb.readUInt32LE(12);
  const json = JSON.parse(glb.subarray(20, 20 + jsonLength).toString("utf8"));
  const binChunk = glb.subarray(20 + jsonLength);
  delete json.animations;
  let jsonBuf = Buffer.from(JSON.stringify(json), "utf8");
  const pad = (4 - (jsonBuf.length % 4)) % 4;
  jsonBuf = Buffer.concat([jsonBuf, Buffer.alloc(pad, 0x20)]);
  const header = Buffer.alloc(12);
  const jsonHeader = Buffer.alloc(8);
  jsonHeader.writeUInt32LE(jsonBuf.length, 0);
  jsonHeader.writeUInt32LE(0x4e4f534a, 4); // "JSON"
  header.writeUInt32LE(0x46546c67, 0); // "glTF"
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(12 + 8 + jsonBuf.length + binChunk.length, 8);
  return Buffer.concat([header, jsonHeader, jsonBuf, binChunk]);
}

async function prepareCharacters() {
  const dir = path.join(root, "public/models/characters");
  await mkdir(dir, { recursive: true });
  for (const [name, url] of Object.entries(CHARACTERS)) {
    const target = path.join(dir, name);
    if (!force && existsSync(target)) continue;
    await writeFile(target, stripAnimations(await download(url)));
    console.log(`[assets] character prepared (animations stripped) → public/models/characters/${name}`);
  }
}

try {
  await copyWasm();
  await fetchModels();
  await prepareCharacters();
} catch (err) {
  console.warn(`[assets] setup incomplete: ${err.message}\n[assets] re-run "npm run setup:assets" when online.`);
}
