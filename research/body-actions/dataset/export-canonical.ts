/**
 * Body Actions V1 → CANONICAL EXPORT for Python/Colab (deterministic; read-only on the NTU folder).
 *
 * For every recording in the FROZEN manifests (research/body-actions/manifests/{train,validation,test}.txt):
 * parse (production parser) → NTUAdapter V1 → ntuCanonicalBodyFrames → lossless arrays. This is CanonicalBody
 * data, NOT Preprocessing V1 output: no window, scale, yaw or standardization is applied.
 *
 * Output (<out>, default artifacts/body-actions-v1):
 *   manifests/           byte copies of the frozen manifest files
 *   canonical/export.json            format, contracts, joint order, class mapping, counts, shard list (+ sha256)
 *   canonical/recordings.json        per recording: split, shard, row, frame offset/count, class, NTU ids, view, …
 *   canonical/<split>-<k>-of-<n>.npz per shard (arrays below; recordings in manifest order)
 *     recording_ids <U20 [R] · frame_offsets <i8 [R+1] · positions <f8 [F,15,3] · joint_state |u1 [F,15]
 *     translation <f8 [F,3] · translation_valid |u1 [F] · frame_status |u1 [F]
 *   joint_state: 0 invalid (confidence 0, position 0) · 1 valid Inferred (0.75) · 2 valid Tracked (1.0)
 *   frame_status: 0 observed · 1 noBody · 2 selectedBodyAbsent · 3 bodyNotTracked (then every joint and the
 *   translation are invalid). timestampMs = row index within the recording · 1000 / 30; sequenceId = recording id.
 *
 *   node research/shared/run-ts.mjs research/body-actions/dataset/export-canonical.ts [--data d] [--out o] [--only a,b] [--shard-size n]
 *     [--canonical-only]   (write canonical/ only — used for the small committed test sample)
 */
import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { isMainThread } from "node:worker_threads";
import { CANONICAL_BODY_JOINTS } from "@/perception/canonical/canonicalBodySpec";
import { MAX_INTERPOLATION_GAP_MS } from "@/perception/constants";
import { NTU_JOINT_CONFIDENCE, NTU_TO_CANONICAL, adaptNtuSequence, ntuCanonicalBodyFrames } from "../ntu/ntuAdapter";
import { NTU_BODY_SELECTION } from "../ntu/ntuBodySelection";
import { parseNtuSkeleton } from "../ntu/ntuParser";
import { BODY_SCHEMA_VERSION, PREPROCESSING_VERSION } from "@/perception/versions";
import { runDatasetPool } from "../ntu/datasetPool";
import { encodeNpz } from "../../shared/npz";

export const EXPORT_FORMAT = "body-actions-v1-canonical";
export const EXPORT_FORMAT_VERSION = 1;
const SPLITS = ["train", "validation", "test"] as const;
const MANIFEST_FILES = ["actions.json", "dataset-config.json", "train.txt", "validation.txt", "test.txt", "excluded.json", "statistics.json", "README.md"];
const FRAME_STATUS = { observed: 0, noBody: 1, selectedBodyAbsent: 2, bodyNotTracked: 3 } as const;
const VIEW: Record<string, string> = { "1-1": "45deg", "1-2": "45deg", "2-1": "profile", "3-2": "profile", "2-2": "front", "3-1": "front" };

type Exported = {
  name: string; frames: number; setup: number; camera: number; performer: number; replication: number; action: number;
  bodyId: string; basis: string; positions: Float64Array; jointState: Uint8Array; translation: Float64Array;
  translationValid: Uint8Array; frameStatus: Uint8Array; inferred: number; valid: number; missingFrames: number;
};

function exportRecording(text: string, fileName: string): Exported {
  const seq = parseNtuSkeleton(text, fileName);
  const a = adaptNtuSequence(seq);
  const fail = (why: string): never => {
    throw new Error(`${seq.meta.name}: ${why}`);
  };
  if (a.status !== "selected" || a.selection.bodyId === null) fail(`adapter selection ${a.status}/${a.selection.ambiguity}`);
  const frames = ntuCanonicalBodyFrames(a);
  const N = frames.length;
  if (N !== seq.frames.length) fail("frame count changed");
  const positions = new Float64Array(N * 45);
  const jointState = new Uint8Array(N * 15);
  const translation = new Float64Array(N * 3);
  const translationValid = new Uint8Array(N);
  const frameStatus = new Uint8Array(N);
  let inferred = 0;
  let valid = 0;
  frames.forEach((f, i) => {
    const reason = a.frames[i].rejectionReason;
    frameStatus[i] = reason === null ? FRAME_STATUS.observed : FRAME_STATUS[reason];
    if (Math.abs(f.timestampMs - (i * 1000) / 30) !== 0) fail(`timestamp of frame ${i}`);
    f.joints.forEach((p, j) => {
      const k = (i * 15 + j) * 3;
      const xyz = [p.position.x, p.position.y, p.position.z];
      if (!xyz.every(Number.isFinite) || !Number.isFinite(p.confidence)) fail(`non-finite joint ${j} frame ${i}`);
      if (!p.valid) {
        if (p.confidence !== 0 || xyz.some((v) => v !== 0)) fail(`invalid joint with data, frame ${i} joint ${j}`);
        return;
      }
      if (reason !== null) fail(`valid joint in missing frame ${i}`);
      positions.set(xyz, k);
      if (p.confidence === NTU_JOINT_CONFIDENCE.tracked) jointState[i * 15 + j] = 2;
      else if (p.confidence === NTU_JOINT_CONFIDENCE.inferred) {
        jointState[i * 15 + j] = 1;
        inferred++;
      } else fail(`unexpected confidence ${p.confidence}`);
      valid++;
    });
    const t = f.translation;
    if (t.valid !== (reason === null)) fail(`translation validity frame ${i}`);
    if (![t.position.x, t.position.y, t.position.z].every(Number.isFinite)) fail(`non-finite translation frame ${i}`);
    if (t.valid && t.confidence !== 1) fail(`translation confidence frame ${i}`);
    translation.set([t.position.x, t.position.y, t.position.z], i * 3);
    translationValid[i] = t.valid ? 1 : 0;
  });
  const m = seq.meta;
  return {
    name: m.name, frames: N, setup: m.setup, camera: m.camera, performer: m.performer, replication: m.replication, action: m.action,
    bodyId: a.selection.bodyId!, basis: a.selection.basis!, positions, jointState, translation, translationValid, frameStatus,
    inferred, valid, missingFrames: a.frames.filter((f) => f.body === null).length,
  };
}

const sha256 = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : fallback;
}

async function main() {
  const dataDir = arg("data", "nturgb+d_skeletons");
  const manifestDir = arg("manifests", "research/body-actions/manifests");
  const out = arg("out", "artifacts/body-actions-v1");
  const shardSize = Number(arg("shard-size", "2000"));
  const only = arg("only", "") ? new Set(arg("only", "").split(",")) : null;
  const t0 = Date.now();

  const config = JSON.parse(readFileSync(path.join(manifestDir, "dataset-config.json"), "utf8"));
  const stats = JSON.parse(readFileSync(path.join(manifestDir, "statistics.json"), "utf8"));
  const actions = JSON.parse(readFileSync(path.join(manifestDir, "actions.json"), "utf8"));
  if (config.name !== "body-actions" || config.version !== "1.0.0" || config.status !== "frozen") throw new Error("not the frozen Body Actions V1");
  if (config.contracts.bodySchemaVersion !== BODY_SCHEMA_VERSION || config.contracts.preprocessingVersion !== PREPROCESSING_VERSION) {
    throw new Error("manifest contracts differ from this code's versions");
  }
  const classOf = new Map<number, number>(actions.classes.map((c: { index: number; ntuAction: number }) => [c.ntuAction, c.index]));
  const lists = Object.fromEntries(
    SPLITS.map((s) => [s, readFileSync(path.join(manifestDir, `${s}.txt`), "utf8").split("\n").filter(Boolean)]),
  ) as Record<(typeof SPLITS)[number], string[]>;
  for (const s of SPLITS) {
    if (lists[s].length !== stats.recordings[s]) throw new Error(`${s}: manifest has ${lists[s].length}, statistics say ${stats.recordings[s]}`);
    for (const n of lists[s]) {
      const m = /^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})$/.exec(n);
      if (!m || !classOf.has(Number(m[5])) || !config.subjects[s].includes(Number(m[3]))) throw new Error(`${s}: ${n} disagrees with class/split metadata`);
      if (!existsSync(path.join(dataDir, `${n}.skeleton`))) throw new Error(`missing NTU recording ${n}.skeleton`);
    }
  }
  if (only) {
    for (const s of SPLITS) lists[s] = lists[s].filter((n) => only.has(n));
    const found = SPLITS.reduce((k, s) => k + lists[s].length, 0);
    if (found !== only.size) throw new Error("--only lists recordings that are not in the frozen manifests");
  }

  const canonicalOnly = process.argv.includes("--canonical-only"); // test samples: manifests are not duplicated
  mkdirSync(path.join(out, "canonical"), { recursive: true });
  if (!canonicalOnly) mkdirSync(path.join(out, "manifests"), { recursive: true });
  const manifestHashes: Record<string, string> = {};
  for (const f of MANIFEST_FILES) {
    if (!canonicalOnly) copyFileSync(path.join(manifestDir, f), path.join(out, "manifests", f));
    manifestHashes[f] = sha256(readFileSync(path.join(manifestDir, f)));
  }

  const recordings: Record<string, unknown>[] = [];
  const shards: Record<string, unknown>[] = [];
  let totalFrames = 0;
  let totalInferred = 0;
  let totalValid = 0;
  let totalMissing = 0;
  for (const split of SPLITS) {
    const names = lists[split];
    const nShards = Math.max(1, Math.ceil(names.length / shardSize));
    for (let k = 0; k < nShards; k++) {
      const part = names.slice(Math.floor((k * names.length) / nShards), Math.floor(((k + 1) * names.length) / nShards));
      if (!part.length) continue;
      const got = new Map<string, Exported>();
      await runDatasetPool<Exported>(import.meta.url, exportRecording, () => part.map((n) => path.join(dataDir, `${n}.skeleton`)), (r, file) => {
        if ("__error" in r) throw new Error(`${path.basename(file)}: ${(r as unknown as { __error: string }).__error}`);
        got.set(r.name, r);
      });
      const recs = part.map((n) => got.get(n)!);
      if (recs.some((r) => !r)) throw new Error("a recording was not exported");
      const F = recs.reduce((s, r) => s + r.frames, 0);
      const positions = new Float64Array(F * 45);
      const jointState = new Uint8Array(F * 15);
      const translation = new Float64Array(F * 3);
      const translationValid = new Uint8Array(F);
      const frameStatus = new Uint8Array(F);
      const offsets = new BigInt64Array(recs.length + 1);
      const file = `${split}-${String(k).padStart(2, "0")}-of-${String(nShards).padStart(2, "0")}.npz`;
      let off = 0;
      recs.forEach((r, row) => {
        offsets[row] = BigInt(off);
        positions.set(r.positions, off * 45);
        jointState.set(r.jointState, off * 15);
        translation.set(r.translation, off * 3);
        translationValid.set(r.translationValid, off);
        frameStatus.set(r.frameStatus, off);
        recordings.push({
          id: r.name, split, shard: file, row, frameOffset: off, frames: r.frames,
          classIndex: classOf.get(r.action), ntuAction: r.action, subject: r.performer, setup: r.setup, camera: r.camera,
          replication: r.replication, view: VIEW[`${r.camera}-${r.replication}`], selectedBodyId: r.bodyId, selectionBasis: r.basis,
          missingFrames: r.missingFrames, inferredJointFraction: Math.round((1e4 * r.inferred) / Math.max(1, r.valid)) / 1e4,
        });
        off += r.frames;
        totalInferred += r.inferred;
        totalValid += r.valid;
        totalMissing += r.missingFrames;
      });
      offsets[recs.length] = BigInt(off);
      const npz = encodeNpz([
        ["recording_ids", { dtype: "<U", shape: [recs.length], strings: recs.map((r) => r.name), width: 20 }],
        ["frame_offsets", { dtype: "<i8", shape: [recs.length + 1], data: offsets }],
        ["positions", { dtype: "<f8", shape: [F, 15, 3], data: positions }],
        ["joint_state", { dtype: "|u1", shape: [F, 15], data: jointState }],
        ["translation", { dtype: "<f8", shape: [F, 3], data: translation }],
        ["translation_valid", { dtype: "|u1", shape: [F], data: translationValid }],
        ["frame_status", { dtype: "|u1", shape: [F], data: frameStatus }],
      ]);
      writeFileSync(path.join(out, "canonical", file), npz);
      shards.push({ file, split, recordings: recs.length, frames: F, bytes: npz.length, sha256: sha256(npz) });
      totalFrames += F;
      console.log(`${file}: ${recs.length} recordings, ${F} frames, ${(npz.length / 1e6).toFixed(1)} MB`);
    }
  }

  const counts = Object.fromEntries(SPLITS.map((s) => [s, lists[s].length]));
  if (!only) {
    for (const s of SPLITS) if (counts[s] !== stats.recordings[s]) throw new Error(`${s} count ${counts[s]} ≠ ${stats.recordings[s]}`);
    if (recordings.length !== 15327) throw new Error(`exported ${recordings.length} recordings, expected 15327`);
  }
  const recordingsJson = JSON.stringify({ format: EXPORT_FORMAT, formatVersion: EXPORT_FORMAT_VERSION, recordings }, null, 0) + "\n";
  writeFileSync(path.join(out, "canonical", "recordings.json"), recordingsJson);
  const exportJson = {
    format: EXPORT_FORMAT,
    formatVersion: EXPORT_FORMAT_VERSION,
    content: "CanonicalBody V1 frames of the selected NTU performer — NOT Preprocessing V1 output (no windows, scale, yaw, standardization)",
    subset: only ? [...only].sort() : null,
    dataset: { name: config.name, version: config.version, status: config.status, manifestSha256: manifestHashes },
    source: { dataset: "NTU RGB+D 60", fps: 30, timestampMs: "row index within recording * 1000 / 30", sequenceId: "recording id" },
    contracts: {
      bodySchemaVersion: BODY_SCHEMA_VERSION,
      preprocessingVersionExpectedByConsumer: PREPROCESSING_VERSION,
      adapter: {
        name: "ntu-adapter-v1", doc: "research/body-actions/docs/ntu-adapter-v1.md", jointConfidence: NTU_JOINT_CONFIDENCE, bodySelection: NTU_BODY_SELECTION,
        mapping: NTU_TO_CANONICAL, coordinates: "canonical = (−x, y, −z) of Kinect camera space, meters, origin = camera",
      },
      maxInterpolationGapMs: MAX_INTERPOLATION_GAP_MS,
    },
    jointOrder: CANONICAL_BODY_JOINTS,
    classes: actions.classes,
    arrays: {
      recording_ids: "<U20 [R]", frame_offsets: "<i8 [R+1] (rows of recording r = frame_offsets[r]:frame_offsets[r+1])",
      positions: "<f8 [F,15,3] canonical meters (0 where invalid)", joint_state: "|u1 [F,15] 0 invalid · 1 Inferred valid (0.75) · 2 Tracked valid (1.0)",
      translation: "<f8 [F,3] (0,0,0) = camera origin", translation_valid: "|u1 [F]",
      frame_status: "|u1 [F] 0 observed · 1 noBody · 2 selectedBodyAbsent · 3 bodyNotTracked",
    },
    counts: { recordings: recordings.length, ...counts, frames: totalFrames, missingFrames: totalMissing, validJoints: totalValid, inferredJoints: totalInferred },
    shards,
    recordingsJsonSha256: sha256(recordingsJson),
    generator: "research/body-actions/dataset/export-canonical.ts",
  };
  writeFileSync(path.join(out, "canonical", "export.json"), JSON.stringify(exportJson, null, 1) + "\n");
  console.log(`exported ${recordings.length} recordings (${JSON.stringify(counts)}), ${totalFrames} frames, ${shards.length} shards in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
}

if (isMainThread) {
  main().catch((e) => {
    console.error(e);
    process.exit(1);
  });
} else {
  void runDatasetPool(import.meta.url, exportRecording, () => [], () => {});
}
