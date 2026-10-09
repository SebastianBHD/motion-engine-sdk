#!/usr/bin/env node
/**
 * Prepares the static assets the app serves locally (nothing is fetched from a
 * CDN at runtime, and no webcam data ever leaves the browser):
 *
 *   public/mediapipe/wasm/*          copied from node_modules/@mediapipe/tasks-vision
 *   public/mediapipe/models/*.task   downloaded once from Google's model bucket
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

try {
  await copyWasm();
  await fetchModels();
} catch (err) {
  console.warn(`[assets] setup incomplete: ${err.message}\n[assets] re-run "npm run setup:assets" when online.`);
}
