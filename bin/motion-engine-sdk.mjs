#!/usr/bin/env node
/**
 * motion-engine-sdk CLI.
 *
 *   npx motion-engine-sdk copy-assets <dir> [--force]
 *
 * Copies the packaged runtime assets (MediaPipe WASM + models, ONNX Runtime WASM, the two production ONNX models and
 * their workers) into <dir>, which the app must serve at the engine's `assets.baseUrl` (default "/motion-engine/").
 *
 * Deterministic and safe to repeat: every file is verified against the packaged manifest (SHA-256); unchanged files
 * are skipped; files that an OLDER copy of this SDK placed there (recorded in its manifest.json) and that no longer
 * exist are removed; unrelated files are never touched. Writing over a file this SDK did not place requires --force.
 */
import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { copyFile, mkdir, readFile, rm, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const ASSETS = path.resolve(here, "../dist/assets");
const USAGE = `Usage: motion-engine-sdk copy-assets <dir> [--force]

  Copies the engine's runtime assets into <dir>. Serve that directory at the URL you pass
  as createMotionEngine({ assets: { baseUrl } }) — default "/motion-engine/", e.g.
    npx motion-engine-sdk copy-assets public/motion-engine`;

const fail = (msg, code = 1) => { console.error(`motion-engine-sdk: ${msg}`); process.exit(code); };
const sha256 = (buf) => createHash("sha256").update(buf).digest("hex");
const readJson = async (file) => JSON.parse(await readFile(file, "utf8"));

async function copyAssets(target, { force }) {
  const manifestFile = path.join(ASSETS, "manifest.json");
  if (!existsSync(manifestFile)) fail(`packaged assets not found at ${ASSETS} (broken installation?)`);
  const manifest = await readJson(manifestFile);
  const dir = path.resolve(target);
  if (existsSync(dir) && !(await stat(dir)).isDirectory()) fail(`${target} exists and is not a directory`);

  const previousFile = path.join(dir, "manifest.json");
  let previous = null;
  if (existsSync(previousFile)) {
    try { previous = await readJson(previousFile); } catch { previous = null; }
    if (previous?.name !== manifest.name) previous = null;
  }
  const ours = new Set((previous?.files ?? []).map((f) => f.path));

  // Refuse to clobber files this SDK did not place there, unless forced.
  const conflicts = [];
  for (const f of manifest.files) {
    const dst = path.join(dir, f.path);
    if (existsSync(dst) && !ours.has(f.path) && sha256(await readFile(dst)) !== f.sha256) conflicts.push(f.path);
  }
  if (existsSync(previousFile) && !previous) conflicts.push("manifest.json");
  if (conflicts.length && !force) {
    fail(`${target} already contains files not placed by motion-engine-sdk:\n  ${conflicts.join("\n  ")}\nUse an empty directory, or --force to overwrite them.`);
  }

  let copied = 0, unchanged = 0;
  for (const f of manifest.files) {
    const src = path.join(ASSETS, f.path);
    const buf = await readFile(src).catch(() => fail(`packaged asset missing: ${f.path}`));
    if (sha256(buf) !== f.sha256) fail(`packaged asset corrupted: ${f.path} (SHA-256 mismatch)`);
    const dst = path.join(dir, f.path);
    if (existsSync(dst) && sha256(await readFile(dst)) === f.sha256) { unchanged++; continue; }
    await mkdir(path.dirname(dst), { recursive: true });
    await copyFile(src, dst);
    copied++;
  }
  // Files an older SDK version placed here that this version no longer ships.
  const current = new Set(manifest.files.map((f) => f.path));
  let removed = 0;
  for (const p of ours) {
    if (!current.has(p) && !p.includes("..")) { await rm(path.join(dir, p), { force: true }); removed++; }
  }
  await writeFile(previousFile, JSON.stringify(manifest, null, 2) + "\n");
  const mb = manifest.files.reduce((s, f) => s + f.bytes, 0) / 1048576;
  console.log(`motion-engine-sdk ${manifest.version}: ${manifest.files.length} assets (${mb.toFixed(1)} MB) in ${target} — ${copied} copied, ${unchanged} unchanged${removed ? `, ${removed} stale removed` : ""}.`);
}

const [command, ...rest] = process.argv.slice(2);
if (!command || command === "help" || command === "--help" || command === "-h") {
  console.log(USAGE);
  process.exit(command ? 0 : 1);
}
if (command !== "copy-assets") fail(`unknown command "${command}"\n\n${USAGE}`, 2);
const force = rest.includes("--force");
const dirs = rest.filter((a) => !a.startsWith("--"));
const unknown = rest.filter((a) => a.startsWith("--") && a !== "--force");
if (unknown.length) fail(`unknown option ${unknown[0]}\n\n${USAGE}`, 2);
if (dirs.length !== 1) fail(`copy-assets needs exactly one target directory\n\n${USAGE}`, 2);
await copyAssets(dirs[0], { force });
