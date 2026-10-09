/**
 * Dataset-wide validation of the NTU adapter (NOT training): parse → select → adapt every
 * recording, stream-aggregate statistics, save nothing per sequence. Bounded memory
 * (one file per worker at a time). Writes <out>/adapter_validation.json and
 * <out>/adapter_unresolved_A001-A049.txt.
 *
 *   node research/shared/run-ts.mjs research/body-actions/ntu/validate-adapter.ts [dataDir] [outDir] [limit]
 */
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { BODY_JOINT_INDEX as J, CANONICAL_BODY_JOINTS } from "@/perception/canonical/canonicalBodySpec";
import { BODY_NORMALIZATION } from "@/perception/constants";
import { NTU_JOINT_CONFIDENCE, adaptNtuSequence, ntuCanonicalBodyFrames } from "./ntuAdapter";
import { parseNtuSkeleton } from "./ntuParser";
import { normalizeBodyWindow } from "@/perception/preprocessing/bodyNormalization";
import { listSkeletonFiles, runDatasetPool } from "./datasetPool";

const [dataDir = "nturgb+d_skeletons", outDir = "tmp/ntu_investigation", limit = "0"] = process.argv.slice(2);
const JN = CANONICAL_BODY_JOINTS.length;
const BONES: [string, number, number][] = [
  ["upperArmL", J.leftShoulder, J.leftElbow], ["forearmL", J.leftElbow, J.leftWrist],
  ["upperArmR", J.rightShoulder, J.rightElbow], ["forearmR", J.rightElbow, J.rightWrist],
  ["thighL", J.leftHip, J.leftKnee], ["shinL", J.leftKnee, J.leftAnkle],
  ["thighR", J.rightHip, J.rightKnee], ["shinR", J.rightKnee, J.rightAnkle],
  ["neckHead", J.shoulderCenter, J.head], ["torso", J.pelvis, J.shoulderCenter],
];

type FileSummary = {
  name: string; action: number; camera: number; replication: number;
  status: string; ambiguity: string | null; basis: string | null; tracks: number; plausible: number; personLike: number;
  frames: number; observed: number; missing: Record<string, number>;
  jointTracked: number[]; jointInferred: number[]; jointInvalid: number[];
  nonFinite: number; invalidWithCoords: number; validNotInFront: number;
  headBelowPelvis: number; leftRightMirrored: number; shoulderPairs: number;
  boneOutOfRange: Record<string, number>; boneChecked: number;
  identityJumps: number; maxStep: number;
  scaleSampleFrames: number; shoulderBothValid: number; shoulderWidthHist: number[];
  wholeSequenceUsable: boolean | null;
};

const WIDTH_BINS = 20; // 0.05 m bins over [0, 1)
const d3 = (a: { x: number; y: number; z: number }, b: { x: number; y: number; z: number }) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);

function job(text: string, fileName: string): FileSummary {
  const seq = parseNtuSkeleton(text, fileName);
  const a = adaptNtuSequence(seq);
  const s: FileSummary = {
    name: seq.meta.name, action: seq.meta.action, camera: seq.meta.camera, replication: seq.meta.replication,
    status: a.status, ambiguity: a.selection.ambiguity, basis: a.selection.basis,
    tracks: a.selection.candidates.length,
    plausible: a.selection.candidates.filter((c) => !c.rejectedBecause.length).length,
    personLike: a.selection.candidates.filter((c) => !c.rejectedBecause.length && c.personLike).length,
    frames: seq.frames.length, observed: 0, missing: {},
    jointTracked: Array(JN).fill(0), jointInferred: Array(JN).fill(0), jointInvalid: Array(JN).fill(0),
    nonFinite: 0, invalidWithCoords: 0, validNotInFront: 0,
    headBelowPelvis: 0, leftRightMirrored: 0, shoulderPairs: 0,
    boneOutOfRange: {}, boneChecked: 0, identityJumps: 0, maxStep: 0,
    scaleSampleFrames: 0, shoulderBothValid: 0, shoulderWidthHist: Array(WIDTH_BINS).fill(0),
    wholeSequenceUsable: null,
  };
  if (a.status !== "selected") return s;
  const frames = ntuCanonicalBodyFrames(a);
  let prevCenter: { x: number; y: number; z: number } | null = null;
  a.frames.forEach((af, i) => {
    if (!af.body) {
      s.missing[af.rejectionReason!] = (s.missing[af.rejectionReason!] ?? 0) + 1;
      return;
    }
    s.observed++;
    const f = frames[i];
    f.joints.forEach((p, j) => {
      const nums = [p.position.x, p.position.y, p.position.z, p.confidence];
      s.nonFinite += nums.filter((v) => !Number.isFinite(v)).length;
      if (!p.valid) {
        s.jointInvalid[j]++;
        if (nums.some((v) => v !== 0)) s.invalidWithCoords++;
      } else {
        if (p.confidence === NTU_JOINT_CONFIDENCE.tracked) s.jointTracked[j]++;
        else s.jointInferred[j]++;
        if (!(p.position.z < 0)) s.validNotInFront++;
      }
    });
    const jt = f.joints;
    if (jt[J.head].valid && jt[J.pelvis].valid && jt[J.head].position.y <= jt[J.pelvis].position.y) s.headBelowPelvis++;
    if (jt[J.leftShoulder].valid && jt[J.rightShoulder].valid) {
      s.shoulderPairs++;
      if (jt[J.leftShoulder].position.x < jt[J.rightShoulder].position.x) s.leftRightMirrored++;
      s.shoulderBothValid++;
      const w = d3(jt[J.leftShoulder].position, jt[J.rightShoulder].position);
      s.shoulderWidthHist[Math.min(WIDTH_BINS - 1, Math.floor(w / 0.05))]++;
      if (w >= BODY_NORMALIZATION.MIN_SHOULDER_WIDTH_M && w <= BODY_NORMALIZATION.MAX_SHOULDER_WIDTH_M) s.scaleSampleFrames++;
    }
    for (const [name, x, y] of BONES) {
      if (!jt[x].valid || !jt[y].valid) continue;
      s.boneChecked++;
      const len = d3(jt[x].position, jt[y].position);
      if (len < 0.03 || len > 0.8) s.boneOutOfRange[name] = (s.boneOutOfRange[name] ?? 0) + 1;
    }
    if (jt[J.shoulderCenter].valid) {
      const c = jt[J.shoulderCenter].position;
      if (prevCenter) {
        const step = d3(c, prevCenter);
        s.maxStep = Math.max(s.maxStep, step);
        if (step > 0.5) s.identityJumps++;
      }
      prevCenter = c;
    }
  });
  s.wholeSequenceUsable = normalizeBodyWindow(frames).normalization.usable;
  return s;
}

// ---- aggregation (main thread) -------------------------------------------------------------
type Group = {
  sequences: number; status: Record<string, number>; ambiguity: Record<string, number>; basis: Record<string, number>;
  tracksPerSequence: Record<string, number>;
  frames: number; observedFrames: number; missingFrames: Record<string, number>; missingFractionHist: number[];
  sequencesWithMissing: number;
  jointTracked: number[]; jointInferred: number[]; jointInvalid: number[];
  nonFinite: number; invalidWithCoords: number; validNotInFront: number;
  headBelowPelvis: number; leftRightMirrored: number; shoulderPairs: number;
  boneOutOfRange: Record<string, number>; boneChecked: number; identityJumps: number; sequencesWithIdentityJump: number;
  scaleSampleFrames: number; shoulderBothValid: number; shoulderWidthHist: number[];
  byView: Record<string, { frames: number; scaleSamples: number }>;
  wholeSequenceUsable: Record<string, number>;
};
const newGroup = (): Group => ({
  sequences: 0, status: {}, ambiguity: {}, basis: {}, tracksPerSequence: {},
  frames: 0, observedFrames: 0, missingFrames: {}, missingFractionHist: Array(11).fill(0), sequencesWithMissing: 0,
  jointTracked: Array(JN).fill(0), jointInferred: Array(JN).fill(0), jointInvalid: Array(JN).fill(0),
  nonFinite: 0, invalidWithCoords: 0, validNotInFront: 0, headBelowPelvis: 0, leftRightMirrored: 0, shoulderPairs: 0,
  boneOutOfRange: {}, boneChecked: 0, identityJumps: 0, sequencesWithIdentityJump: 0,
  scaleSampleFrames: 0, shoulderBothValid: 0, shoulderWidthHist: Array(WIDTH_BINS).fill(0), byView: {}, wholeSequenceUsable: {},
});
const inc = (o: Record<string, number>, k: string, n = 1) => (o[k] = (o[k] ?? 0) + n);
const groups = { "A001-A049": newGroup(), "A050-A060": newGroup() };
const unresolvedSingle: string[] = [];
const parseErrors: string[] = [];
let t0 = 0;

void runDatasetPool<FileSummary>(
  import.meta.url,
  job,
  () => {
    t0 = Date.now();
    return listSkeletonFiles(dataDir, Number(limit));
  },
  (r, file, done, total) => {
    if ("__error" in r) {
      parseErrors.push(`${path.basename(file)}: ${(r as unknown as { __error: string }).__error}`);
      return;
    }
    const g = groups[r.action <= 49 ? "A001-A049" : "A050-A060"];
    g.sequences++;
    inc(g.status, r.status);
    if (r.ambiguity) inc(g.ambiguity, r.ambiguity);
    if (r.basis) inc(g.basis, r.basis);
    inc(g.tracksPerSequence, String(r.tracks));
    if (r.action <= 49 && r.status !== "selected") unresolvedSingle.push(`${r.name}\t${r.status}${r.ambiguity ? `:${r.ambiguity}` : ""}`);
    if (r.status === "selected") {
      g.frames += r.frames;
      g.observedFrames += r.observed;
      for (const [k, v] of Object.entries(r.missing)) inc(g.missingFrames, k, v);
      const miss = r.frames - r.observed;
      if (miss) g.sequencesWithMissing++;
      g.missingFractionHist[Math.min(10, Math.floor((miss / r.frames) * 10))]++;
      for (let j = 0; j < JN; j++) {
        g.jointTracked[j] += r.jointTracked[j];
        g.jointInferred[j] += r.jointInferred[j];
        g.jointInvalid[j] += r.jointInvalid[j];
      }
      g.nonFinite += r.nonFinite;
      g.invalidWithCoords += r.invalidWithCoords;
      g.validNotInFront += r.validNotInFront;
      g.headBelowPelvis += r.headBelowPelvis;
      g.leftRightMirrored += r.leftRightMirrored;
      g.shoulderPairs += r.shoulderPairs;
      g.boneChecked += r.boneChecked;
      for (const [k, v] of Object.entries(r.boneOutOfRange)) inc(g.boneOutOfRange, k, v);
      g.identityJumps += r.identityJumps;
      if (r.identityJumps) g.sequencesWithIdentityJump++;
      g.scaleSampleFrames += r.scaleSampleFrames;
      g.shoulderBothValid += r.shoulderBothValid;
      r.shoulderWidthHist.forEach((v, i) => (g.shoulderWidthHist[i] += v));
      const view = `C${r.camera}R${r.replication}`;
      g.byView[view] ??= { frames: 0, scaleSamples: 0 };
      g.byView[view].frames += r.observed;
      g.byView[view].scaleSamples += r.scaleSampleFrames;
      inc(g.wholeSequenceUsable, String(r.wholeSequenceUsable));
    }
    if (done % 5000 === 0 || done === total) console.log(`${done}/${total} files ${((Date.now() - t0) / 1000).toFixed(0)}s`);
  },
).then(() => {
  if (!t0) return;
  const pct = (a: number, b: number) => (b ? Math.round((1e4 * a) / b) / 100 : 0);
  const report = {
    dataset: dataDir,
    elapsedSeconds: Math.round((Date.now() - t0) / 1000),
    parseErrors,
    groups: Object.fromEntries(
      Object.entries(groups).map(([k, g]) => [
        k,
        {
          ...g,
          jointValidity: Object.fromEntries(
            CANONICAL_BODY_JOINTS.map((name, j) => {
              const n = g.jointTracked[j] + g.jointInferred[j] + g.jointInvalid[j];
              return [name, { validPct: pct(g.jointTracked[j] + g.jointInferred[j], n), trackedPct: pct(g.jointTracked[j], n), inferredPct: pct(g.jointInferred[j], n), invalidPct: pct(g.jointInvalid[j], n) }];
            }),
          ),
          scaleSamplePctOfObservedFrames: pct(g.scaleSampleFrames, g.observedFrames),
          scaleSamplePctByView: Object.fromEntries(Object.entries(g.byView).sort().map(([v, x]) => [v, pct(x.scaleSamples, x.frames)])),
          leftRightMirroredPct: pct(g.leftRightMirrored, g.shoulderPairs),
          headBelowPelvisPctOfObserved: pct(g.headBelowPelvis, g.observedFrames),
        },
      ]),
    ),
  };
  mkdirSync(outDir, { recursive: true });
  writeFileSync(path.join(outDir, "adapter_validation.json"), JSON.stringify(report, null, 1));
  writeFileSync(path.join(outDir, "adapter_unresolved_A001-A049.txt"), unresolvedSingle.sort().join("\n") + "\n");
  console.log(JSON.stringify(report, (k, v) => (["jointTracked", "jointInferred", "jointInvalid", "byView"].includes(k) ? undefined : v), 1));
});
