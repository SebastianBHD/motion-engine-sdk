/**
 * Body Actions V1 design — per-recording analysis of the candidate NTU actions with the
 * PRODUCTION adapter and the UNCHANGED Preprocessing V1. Read-only; nothing is trained.
 * One JSON line per recording → <out>/recordings.jsonl.gz (analyzed by summarize_candidates.py).
 *
 *   node research/shared/run-ts.mjs research/body-actions/dataset/analyze-candidates.ts [dataDir] [outDir]
 *
 * Scale-fallback variants below are HYPOTHESES evaluated offline; Preprocessing V1 is not changed.
 */
import { createWriteStream, mkdirSync } from "node:fs";
import path from "node:path";
import { createGzip } from "node:zlib";
import type { Vec3 } from "@/math/types";
import { BODY_JOINT_INDEX as J } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame, CanonicalPoint } from "@/perception/canonical/types";
import { BODY_NORMALIZATION, MAX_INTERPOLATION_GAP_MS } from "@/perception/constants";
import { NTU_JOINT_CONFIDENCE, adaptNtuSequence, ntuCanonicalBodyFrames } from "../ntu/ntuAdapter";
import { parseNtuSkeleton } from "../ntu/ntuParser";
import { normalizeBodyWindow } from "@/perception/preprocessing/bodyNormalization";
import { resampleBodyFrames } from "@/perception/temporal/resampler";
import { listSkeletonFiles, runDatasetPool } from "../ntu/datasetPool";
import { CANDIDATE_ACTIONS } from "./candidates";

const [dataDir = "nturgb+d_skeletons", outDir = "tmp/ntu_investigation/body_actions"] = process.argv.slice(2);

const SPECS = { W60s1: [60, 1], W30s1: [30, 1], W30s2: [30, 2], W45s2: [45, 2] } as const;
const RESAMPLE_T = [30, 60];
const HOP = 5;
const C = BODY_NORMALIZATION;

const dist = (a: Vec3, b: Vec3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const median = (v: number[]) => {
  if (!v.length) return null;
  const s = [...v].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const q = (v: number[], p: number) => {
  if (!v.length) return null;
  const s = [...v].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
};
const r4 = (x: number | null) => (x === null || !Number.isFinite(x) ? null : Math.round(x * 1e4) / 1e4);
const invalid = (t: number, id: string): CanonicalBodyFrame => ({
  timestampMs: t,
  sequenceId: id,
  joints: Array.from({ length: 15 }, (): CanonicalPoint => ({ position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false })),
  translation: { position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false },
  rejectedReason: "padding",
});
const pair = (f: CanonicalBodyFrame, a: number, b: number) => (f.joints[a].valid && f.joints[b].valid ? dist(f.joints[a].position, f.joints[b].position) : null);

/** Window over frames [start, start+(T−1)s] at stride s; indices outside the sequence are padding (invalid). */
function windowFrames(frames: CanonicalBodyFrame[], start: number, T: number, s: number): CanonicalBodyFrame[] {
  return Array.from({ length: T }, (_, i) => {
    const k = start + i * s;
    return k >= 0 && k < frames.length ? frames[k] : invalid(k * (1000 / 30), frames[0].sequenceId);
  });
}

function job(text: string, fileName: string) {
  const meta = /A(\d{3})/.exec(fileName);
  if (!meta || !CANDIDATE_ACTIONS.includes(Number(meta[1]))) return null;
  const seq = parseNtuSkeleton(text, fileName);
  const a = adaptNtuSequence(seq);
  const m = seq.meta;
  const row: Record<string, unknown> = {
    name: m.name, S: m.setup, C: m.camera, P: m.performer, R: m.replication, A: m.action,
    status: a.status, ambiguity: a.selection.ambiguity, frames: seq.frames.length,
  };
  if (a.status !== "selected") return row;
  const frames = ntuCanonicalBodyFrames(a);
  const N = frames.length;
  const observed = a.frames.filter((f) => f.body).length;
  const firstObs = a.frames.findIndex((f) => f.body);
  let lastObs = -1;
  a.frames.forEach((f, i) => f.body && (lastObs = i));
  let valid = 0;
  let inferred = 0;
  let framesWithInferred = 0;
  const inferredByJoint = Array(15).fill(0);
  const sw: number[] = [];
  const hw: number[] = [];
  const torso: number[] = [];
  let swInRange = 0;
  for (const f of frames) {
    if (f.rejectedReason) continue;
    let any = false;
    f.joints.forEach((p, j) => {
      if (!p.valid) return;
      valid++;
      if (p.confidence === NTU_JOINT_CONFIDENCE.inferred) {
        inferred++;
        inferredByJoint[j]++;
        any = true;
      }
    });
    if (any) framesWithInferred++;
    const w = pair(f, J.leftShoulder, J.rightShoulder);
    if (w !== null) {
      sw.push(w);
      if (w >= C.MIN_SHOULDER_WIDTH_M && w <= C.MAX_SHOULDER_WIDTH_M) swInRange++;
    }
    const h = pair(f, J.leftHip, J.rightHip);
    if (h !== null) hw.push(h);
    const t = pair(f, J.pelvis, J.shoulderCenter);
    if (t !== null) torso.push(t);
  }
  const whole = normalizeBodyWindow(frames).normalization;

  // residual yaw check: hip line after the V1 yaw rotation (0° = on +X like the shoulders)
  let hipResidualDeg: number | null = null;
  if (whole.usable) {
    const angles: number[] = [];
    for (const f of frames) {
      if (!f.joints[J.leftHip].valid || !f.joints[J.rightHip].valid) continue;
      const d = { x: f.joints[J.leftHip].position.x - f.joints[J.rightHip].position.x, z: f.joints[J.leftHip].position.z - f.joints[J.rightHip].position.z };
      const x = whole.yawCos * d.x + whole.yawSin * d.z;
      const z = -whole.yawSin * d.x + whole.yawCos * d.z;
      angles.push((Math.atan2(z, x) * 180) / Math.PI);
    }
    hipResidualDeg = median(angles);
  }

  // fixed windows: center crop / padding; sliding (hop 5) usability
  const windows: Record<string, unknown> = {};
  for (const [key, [T, s]] of Object.entries(SPECS)) {
    const span = (T - 1) * s + 1;
    const fits = N >= span;
    const start = fits ? Math.floor((N - span) / 2) : 0; // short: real frames first, padding after
    const center = normalizeBodyWindow(windowFrames(frames, start, T, s)).normalization;
    let slides = 0;
    let slidesUsable = 0;
    if (fits) {
      for (let st = 0; st + span <= N; st += HOP) {
        slides++;
        if (normalizeBodyWindow(windowFrames(frames, st, T, s)).normalization.usable) slidesUsable++;
      }
    }
    windows[key] = { fits, coverage: r4(Math.min(1, span / N)), centerUsable: center.usable, slides, slidesUsable };
  }

  // complete-sequence resampling to T (existing resampler, arbitrary target times, 150 ms gap rule)
  const resampled: Record<string, boolean> = {};
  const t0 = frames[0].timestampMs;
  const t1 = frames[N - 1].timestampMs;
  for (const T of RESAMPLE_T) {
    const times = Array.from({ length: T }, (_, i) => t0 + ((t1 - t0) * i) / (T - 1));
    resampled[`R${T}`] = normalizeBodyWindow(resampleBodyFrames(frames, times, MAX_INTERPOLATION_GAP_MS)).normalization.usable;
  }

  // glitch jumps (> 0.5 m between consecutive observed frames), per canonical joint
  const jumpsByJoint = Array(15).fill(0);
  let centerJumps = 0;
  let spikes = 0;
  const jumpFrames: number[] = [];
  for (let i = 1; i < N; i++) {
    const f = frames[i];
    const p = frames[i - 1];
    if (f.rejectedReason || p.rejectedReason) continue;
    for (let j = 0; j < 15; j++) {
      const d = pair({ ...f, joints: [f.joints[j], p.joints[j]] } as CanonicalBodyFrame, 0, 1);
      if (d !== null && d > 0.5) jumpsByJoint[j]++;
    }
    const d = pair({ ...f, joints: [f.joints[J.shoulderCenter], p.joints[J.shoulderCenter]] } as CanonicalBodyFrame, 0, 1);
    if (d !== null && d > 0.5) {
      centerJumps++;
      jumpFrames.push(i);
      // isolated spike: returns within 3 frames to < 0.15 m of the pre-jump position
      for (let k = i + 1; k <= Math.min(N - 1, i + 3); k++) {
        const back = pair({ ...f, joints: [frames[k].joints[J.shoulderCenter], p.joints[J.shoulderCenter]] } as CanonicalBodyFrame, 0, 1);
        if (back !== null && back < 0.15) {
          spikes++;
          break;
        }
      }
    }
  }
  // effect on normalized tensors (whole-sequence window): per-frame max joint step in normalized units
  let normJumpStep: number | null = null;
  let normStepP99: number | null = null;
  if (whole.usable && centerJumps) {
    const w = normalizeBodyWindow(frames);
    const steps: number[] = [];
    const atJumps: number[] = [];
    for (let t = 1; t < N; t++) {
      let mx = 0;
      for (let j = 0; j < 15; j++) {
        if (!w.mask[t * 15 + j] || !w.mask[(t - 1) * 15 + j]) continue;
        const k = (t * 15 + j) * 3;
        const k0 = ((t - 1) * 15 + j) * 3;
        mx = Math.max(mx, Math.hypot(w.positions[k] - w.positions[k0], w.positions[k + 1] - w.positions[k0 + 1], w.positions[k + 2] - w.positions[k0 + 2]));
      }
      (jumpFrames.includes(t) ? atJumps : steps).push(mx);
    }
    normJumpStep = median(atJumps);
    normStepP99 = q(steps, 0.99);
  }

  Object.assign(row, {
    observed, missing: N - observed, leadMissing: firstObs, trailMissing: N - 1 - lastObs,
    validRate: r4(valid / (observed * 15)), inferredRate: r4(inferred / valid), framesWithInferred: r4(framesWithInferred / observed),
    inferredByJoint,
    v1Usable: whole.usable, v1Reason: whole.reason, v1ScaleSamples: whole.scaleSampleCount, v1Scale: r4(whole.scale),
    v1YawEstimated: whole.yawEstimated, v1YawDeg: r4((whole.yawRad * 180) / Math.PI), hipResidualDeg: r4(hipResidualDeg),
    swMedian: r4(median(sw)), swP10: r4(q(sw, 0.1)), swInRangeFrac: r4(swInRange / observed), swCount: sw.length,
    hwMedian: r4(median(hw)), hwP10: r4(q(hw, 0.1)), hwP90: r4(q(hw, 0.9)),
    torsoMedian: r4(median(torso)), torsoP10: r4(q(torso, 0.1)), torsoP90: r4(q(torso, 0.9)), torsoCount: torso.length,
    windows, resampled,
    centerJumps, spikes, jumpsByJoint, normJumpStep: r4(normJumpStep), normStepP99: r4(normStepP99),
  });
  return row;
}

let gz: ReturnType<typeof createGzip> | null = null;
let n = 0;
void runDatasetPool<Record<string, unknown> | null>(
  import.meta.url,
  job,
  () => {
    mkdirSync(outDir, { recursive: true });
    gz = createGzip();
    gz.pipe(createWriteStream(path.join(outDir, "recordings.jsonl.gz")));
    return listSkeletonFiles(dataDir).filter((f) => CANDIDATE_ACTIONS.includes(Number(/A(\d{3})\.skeleton$/.exec(f)![1])));
  },
  (row, _file, done, total) => {
    if (row && !("__error" in row)) {
      gz!.write(JSON.stringify(row) + "\n");
      n++;
    } else if (row) console.error(row);
    if (done % 5000 === 0 || done === total) console.log(`${done}/${total}`);
  },
).then(() => {
  if (!gz) return;
  gz.end();
  console.log(`wrote ${n} recordings`);
});
