/**
 * Writes the Hand Gestures V1 artifact (deterministic bytes for identical input + config):
 *
 *   artifact.json                   versions, frozen policy, sampling config, source identity, sha256 of every file
 *   manifest/<split>.jsonl.gz       one JSON object per ELIGIBLE row, line i ↔ feature row i
 *   features/<split>.npz            X <f4 [N, 92] · y <i8 [N] · provenance |u1 [N] · handCount |u1 [N]
 *   selections/<name>.npz           <split> <i8 [K]: selected row indices (ascending) per split
 *   selections/<name>.json          the sampling config + resulting counts
 *   report.json, SUMMARY.md         statistics, rejection accounting
 *   python/hand_gestures_v1_dataset.py   reference loader (copy)
 */
import { createHash } from "node:crypto";
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { gzipSync } from "node:zlib";
import { HAND_GESTURES_CLASSES_VERSION, HAND_GESTURES_V1_CLASSES } from "@/perception/handGestures/model/contract";
import { HAND_GESTURE_FEATURE_LAYOUT, HAND_GESTURE_FEATURE_NAMES, HAND_GESTURE_FEATURE_SIZE } from "@/perception/handGestures/model/hand2DFeatures";
import { HAND_GESTURE_2D_CONTRACT_VERSIONS } from "@/perception/versions";
import { encodeNpz } from "../../shared/npz";
import type { BuildResult, ManifestRow } from "./hagridV1Builder";
import { HAGRID_NO_GESTURE, HAGRID_SPLITS, HAGRID_V1_SOURCE, PROVENANCE_CODE } from "./hagridV1Policy";
import type { NoGestureSamplingConfig } from "./noGestureSampler";

export const HAND_GESTURES_V1_DATASET = Object.freeze({ name: "hand-gestures-v1", datasetVersion: 1, exporterVersion: 1 });

/** Reference Python loader copied into the artifact (path relative to the repository root = working directory). */
export const DEFAULT_LOADER_PATH = "research/hand-gestures/training/hand_gestures_v1_dataset.py";

const manifestLine = (r: ManifestRow) =>
  JSON.stringify({
    row: r.row,
    sampleId: r.sampleId,
    split: r.split,
    classId: r.classId,
    className: r.className,
    provenance: r.provenance,
    sourceClass: r.sourceClass,
    sourceFile: r.sourceFile,
    imageId: r.imageId,
    userId: r.userId,
    boxIndices: r.boxIndices,
    landmarkSetIndices: r.landmarkSetIndices,
    handCount: r.handCount,
  });

export function frozenPolicy(sampling: NoGestureSamplingConfig) {
  return {
    classes: HAND_GESTURES_V1_CLASSES.map((c) => ({ ...c, hagridSourceClass: HAGRID_V1_SOURCE[c.name] })),
    noGestureProvenances: {
      dedicated_no_gesture: `every '${HAGRID_NO_GESTURE}' box of the dedicated '${HAGRID_NO_GESTURE}' source file, one hand per sample`,
      secondary_no_gesture: "every 'no_gesture' box inside a record of one of the 13 V1 single-hand gesture source files, one hand per sample",
    },
    excludedSources: "every HaGRID source class that is not a V1 class source (e.g. holy, hand_heart2, stop, three…): never relabelled, never used as no_gesture",
    singleHand: "the record's ONE gesture-labelled box must own exactly one associated, non-duplicate, valid landmark set; exported alone (slot A; slot B and pair zero)",
    twoHand: "record with exactly two boxes, both gesture-labelled, each owning a distinct associated, non-duplicate, valid landmark set; slots ordered by wrist image x; otherwise rejected (never downgraded)",
    association: "geometric (production HaGRID adapter); landmark/box index alignment is never assumed",
    splits: "official HaGRID split directories train / val / test; no records are moved",
    missingUser: "records with missing/empty user_id are dropped from every split",
    leakage: "val and test are authoritative: any user id seen in ANY val/test record (any source class) is removed from train; val/test untouched; post-filter intersections asserted empty",
    augmentation: "none: canonical original samples only (mirror / aspect transforms are training-time)",
    rowOrder: "per split: classId, sourceFile, imageId, provenance (gesture < dedicated < secondary), boxIndices",
    noGestureSampling: sampling,
  };
}

function sha256(file: string) {
  return createHash("sha256").update(readFileSync(file)).digest("hex");
}

export function writeHandGesturesV1Artifact(
  result: BuildResult,
  outDir: string,
  sampling: NoGestureSamplingConfig,
  extra: { sourceRoot?: string; loaderPath?: string } = {},
) {
  const loader = path.resolve(extra.loaderPath ?? DEFAULT_LOADER_PATH);
  const written: string[] = [];
  const write = (rel: string, data: Buffer | string) => {
    const full = path.join(outDir, rel);
    mkdirSync(path.dirname(full), { recursive: true });
    writeFileSync(full, data);
    written.push(rel);
  };
  for (const split of HAGRID_SPLITS) {
    const d = result.splits[split];
    const n = d.rows.length;
    write(`manifest/${split}.jsonl.gz`, gzipSync(Buffer.from(d.rows.map(manifestLine).join("\n") + (n ? "\n" : ""), "utf8"), { level: 9 }));
    write(
      `features/${split}.npz`,
      encodeNpz([
        ["X", { dtype: "<f4", shape: [n, HAND_GESTURE_FEATURE_SIZE], data: d.X }],
        ["y", { dtype: "<i8", shape: [n], data: BigInt64Array.from(d.rows, (r) => BigInt(r.classId)) }],
        ["provenance", { dtype: "|u1", shape: [n], data: Uint8Array.from(d.rows, (r) => PROVENANCE_CODE[r.provenance]) }],
        ["handCount", { dtype: "|u1", shape: [n], data: Uint8Array.from(d.rows, (r) => r.handCount) }],
      ]),
    );
  }
  write(
    `selections/${sampling.name}.npz`,
    encodeNpz(HAGRID_SPLITS.map((s) => [s, { dtype: "<i8", shape: [result.splits[s].selected.length], data: BigInt64Array.from(result.splits[s].selected, (r) => BigInt(r)) }])),
  );
  const ng = result.report.noGesture as Record<string, unknown>;
  write(`selections/${sampling.name}.json`, JSON.stringify({ config: sampling, perSplit: Object.fromEntries(HAGRID_SPLITS.map((s) => [s, { selectedRows: result.splits[s].selected.length, noGesture: ng[s] }])) }, null, 1) + "\n");
  write("report.json", JSON.stringify(result.report, null, 1) + "\n");
  write("SUMMARY.md", summary(result));
  mkdirSync(path.join(outDir, "python"), { recursive: true });
  copyFileSync(loader, path.join(outDir, "python/hand_gestures_v1_dataset.py"));
  written.push("python/hand_gestures_v1_dataset.py");

  const artifact = {
    artifact: HAND_GESTURES_V1_DATASET.name,
    datasetVersion: HAND_GESTURES_V1_DATASET.datasetVersion,
    exporterVersion: HAND_GESTURES_V1_DATASET.exporterVersion,
    contracts: {
      classesVersion: HAND_GESTURES_CLASSES_VERSION,
      ...HAND_GESTURE_2D_CONTRACT_VERSIONS,
      features: { dtype: "float32", size: HAND_GESTURE_FEATURE_SIZE, layout: HAND_GESTURE_FEATURE_LAYOUT, names: HAND_GESTURE_FEATURE_NAMES },
      pipeline: "HaGRID record → adaptHagridSample (research/hand-gestures/hagrid) → CanonicalHand2D → R1 buildHandGestureStaticFeatures (src/perception/handGestures/model/hand2DFeatures.ts)",
    },
    source: { dataset: "HaGRIDv2 annotations (hukenovs/hagrid; annotations only, no images)", root: extra.sourceRoot ?? "annotations", files: result.sources },
    policy: frozenPolicy(sampling),
    formats: {
      manifest: "gzip JSONL, UTF-8, one object per eligible row; line i (0-based) ↔ row i of features/<split>.npz",
      features: "NumPy .npz (zip of .npy v1.0, little-endian, C order): X <f4 [N,92], y <i8 [N] (class id), provenance |u1 [N] (0 gesture, 1 dedicated_no_gesture, 2 secondary_no_gesture), handCount |u1 [N]",
      selection: "NumPy .npz: one <i8 array per split = selected row indices, ascending",
    },
    totals: result.report.totals,
    files: Object.fromEntries(written.sort().map((rel) => [rel, { bytes: readFileSync(path.join(outDir, rel)).length, sha256: sha256(path.join(outDir, rel)) }])),
  };
  writeFileSync(path.join(outDir, "artifact.json"), JSON.stringify(artifact, null, 1) + "\n");
  return artifact;
}

function summary(result: BuildResult): string {
  const pc = result.report.perClass as Record<string, Record<string, Record<string, number>>>;
  const lines = [
    "# Hand Gestures V1 — HaGRID export summary",
    "",
    "Counts per class and split: candidates → removed (missing user / leakage) → rejected → eligible → selected.",
    "",
    "| id | class | split | candidates | missing user | leakage | rejected | eligible | eligible users | selected | selected users |",
    "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
  ];
  for (const c of HAND_GESTURES_V1_CLASSES) {
    for (const s of HAGRID_SPLITS) {
      const v = pc[c.name][s];
      lines.push(`| ${c.id} | ${c.name} | ${s} | ${v.candidates} | ${v.removedMissingUser} | ${v.removedLeakage} | ${v.rejected} | ${v.eligible} | ${v.eligibleUsers} | ${v.selected} | ${v.selectedUsers} |`);
    }
  }
  lines.push("", "Totals: " + JSON.stringify(result.report.totals), "");
  return lines.join("\n");
}
