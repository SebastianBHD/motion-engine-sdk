/**
 * Body Actions V1 freeze — per-recording frame flags for the 17 V1 actions (production adapter +
 * UNCHANGED Preprocessing V1). Read-only on the dataset.
 *
 * flags: one char per SOURCE frame
 *   "0" missing (adapter: no selected body this frame)
 *   "1" observed, no Preprocessing V1 scale sample (shoulders invalid or width ∉ [0.15, 0.70] m)
 *   "2" observed with a scale sample
 * A T=30 window is usable under Preprocessing V1 ⇔ ≥ ceil(0.5·30) = 15 of its steps are "2"
 * (missing / padded steps still count toward T). `tsEval` = the REAL normalizeBodyWindow result
 * for every deterministic evaluation window (independent cross-check of the Python policy).
 *
 *   node research/shared/run-ts.mjs research/body-actions/dataset/export-frame-flags.ts [dataDir] [outDir]
 */
import { createWriteStream, mkdirSync } from "node:fs";
import path from "node:path";
import { createGzip } from "node:zlib";
import { BODY_JOINT_INDEX as J } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame, CanonicalPoint } from "@/perception/canonical/types";
import { BODY_NORMALIZATION } from "@/perception/constants";
import { adaptNtuSequence, ntuCanonicalBodyFrames } from "../ntu/ntuAdapter";
import { parseNtuSkeleton } from "../ntu/ntuParser";
import { normalizeBodyWindow } from "@/perception/preprocessing/bodyNormalization";
import { listSkeletonFiles, runDatasetPool } from "../ntu/datasetPool";

export const V1_ACTIONS: readonly number[] = [6, 7, 8, 9, 10, 22, 23, 24, 26, 27, 31, 35, 38, 39, 40, 42, 43];
const T = 30;
const STRIDE = 2;
const HOP = 5;
const SPAN = (T - 1) * STRIDE + 1; // 59 source frames
const [dataDir = "nturgb+d_skeletons", outDir = "tmp/ntu_investigation/body_actions"] = process.argv.slice(2);

/** Deterministic evaluation windows (mirrors research/body-actions/training/window_policy.py): end frames N−1, N−1−HOP, … */
function evalWindowEnds(n: number): number[] {
  if (n < SPAN) return [n - 1];
  const ends: number[] = [];
  for (let e = n - 1; e - (SPAN - 1) >= 0; e -= HOP) ends.push(e);
  return ends;
}

const missing = (): CanonicalBodyFrame => ({
  timestampMs: 0,
  sequenceId: "pad",
  joints: Array.from({ length: 15 }, (): CanonicalPoint => ({ position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false })),
  translation: { position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false },
  rejectedReason: "outsideRecording",
});

function job(text: string, fileName: string) {
  const a0 = Number(/A(\d{3})/.exec(fileName)![1]);
  if (!V1_ACTIONS.includes(a0)) return null;
  const seq = parseNtuSkeleton(text, fileName);
  const a = adaptNtuSequence(seq);
  const m = seq.meta;
  const base = { name: m.name, S: m.setup, C: m.camera, P: m.performer, R: m.replication, A: m.action, frames: seq.frames.length,
    status: a.status, ambiguity: a.selection.ambiguity };
  if (a.status !== "selected") return base;
  const frames = ntuCanonicalBodyFrames(a);
  let flags = "";
  let centerJumps = 0;
  frames.forEach((f, i) => {
    if (f.rejectedReason) {
      flags += "0";
      return;
    }
    const l = f.joints[J.leftShoulder];
    const r = f.joints[J.rightShoulder];
    const w = l.valid && r.valid ? Math.hypot(l.position.x - r.position.x, l.position.y - r.position.y, l.position.z - r.position.z) : -1;
    flags += w >= BODY_NORMALIZATION.MIN_SHOULDER_WIDTH_M && w <= BODY_NORMALIZATION.MAX_SHOULDER_WIDTH_M ? "2" : "1";
    const p = frames[i - 1];
    if (p && !p.rejectedReason && f.joints[J.shoulderCenter].valid && p.joints[J.shoulderCenter].valid) {
      const c = f.joints[J.shoulderCenter].position;
      const d = p.joints[J.shoulderCenter].position;
      if (Math.hypot(c.x - d.x, c.y - d.y, c.z - d.z) > 0.5) centerJumps++;
    }
  });
  const tsEval = evalWindowEnds(frames.length).map((e) => {
    const w = Array.from({ length: T }, (_, i) => e - (T - 1 - i) * STRIDE).map((k) => (k >= 0 ? frames[k] : missing()));
    return normalizeBodyWindow(w).normalization.usable;
  });
  return { ...base, flags, centerJumps, tsEval };
}

let gz: ReturnType<typeof createGzip> | null = null;
let n = 0;
void runDatasetPool<Record<string, unknown> | null>(
  import.meta.url,
  job,
  () => {
    mkdirSync(outDir, { recursive: true });
    gz = createGzip();
    gz.pipe(createWriteStream(path.join(outDir, "frame_flags.jsonl.gz")));
    return listSkeletonFiles(dataDir).filter((f) => V1_ACTIONS.includes(Number(/A(\d{3})\.skeleton$/.exec(f)![1])));
  },
  (row) => {
    if (row && "__error" in row) throw new Error(String(row.__error));
    if (row) {
      gz!.write(JSON.stringify(row) + "\n");
      n++;
    }
  },
).then(() => {
  if (!gz) return;
  gz.end();
  console.log(`wrote ${n} recordings`);
});
