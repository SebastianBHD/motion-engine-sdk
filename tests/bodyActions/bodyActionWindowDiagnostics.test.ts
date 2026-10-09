import { describe, expect, it } from "vitest";
import { BODY_JOINT_INDEX, CANONICAL_BODY_JOINTS } from "@/perception/canonical/canonicalBodySpec";
import { ACTION_DIAGNOSTIC_JOINT_GROUPS, MODEL_INPUT_JOINT_GROUPS, summarizeBodyWindow } from "@/perception/bodyActions/model/windowDiagnostics";
import { buildBodyWindow } from "@/perception/windows";
import { bodyFrame } from "../perception/builders";
import { snapshotBodySource } from "@/perception/bodyActions/runtime/sourceDiagnostics";
import { rawBody, rawFrame } from "../fixtures/raw";
const window = () => buildBodyWindow(Array.from({ length: 61 }, (_, i) => bodyFrame(i * 1000 / 30)), 0, 60, { length: 30, stride: 2 })!;

describe("exact model-window diagnostics", () => {
  it("reports all 15 joints as 30/30 in a fully valid, stationary window", () => {
    const w = window(), summary = summarizeBodyWindow(w);
    expect(Object.keys(summary.joints)).toEqual(CANONICAL_BODY_JOINTS);
    for (const joint of Object.values(summary.joints)) expect(joint).toEqual({ validTimesteps: 30, adjacentValidPairs: 29, movement: 0 });
    expect(summary.root).toEqual({ validTimesteps: 30, adjacentValidPairs: 29, movement: 0 });
    expect(summary.startMs).toBe(w.timestampsMs[0]);
    expect(summary.endMs).toBe(2000);
    expect(summary.shoulderWidthMeters).toBe(w.normalization.scale);
  });

  it("counts each canonical mask independently, including missing ankles and wrists", () => {
    const w = window();
    const counts = { leftAnkle: 12, rightAnkle: 8, leftWrist: 24, rightWrist: 20, leftKnee: 0 } as const;
    for (const [joint, valid] of Object.entries(counts)) {
      const index = BODY_JOINT_INDEX[joint as keyof typeof counts];
      for (let t = valid; t < 30; t++) w.tensors.mask[t * 15 + index] = 0;
    }
    w.tensors.rootMask.fill(0);
    const summary = summarizeBodyWindow(w);
    for (const [joint, valid] of Object.entries(counts)) expect(summary.joints[joint as keyof typeof counts].validTimesteps).toBe(valid);
    expect(summary.joints.pelvis.validTimesteps).toBe(30);
    expect(summary.root.validTimesteps).toBe(0);
    expect(summary.root.movement).toBeNull();
  });

  it("maps full and action-related groups to the correct canonical names", () => {
    expect(MODEL_INPUT_JOINT_GROUPS.map(g => [...g.joints])).toEqual([
      ["pelvis", "shoulderCenter", "head"], ["leftShoulder", "leftElbow", "leftWrist"],
      ["rightShoulder", "rightElbow", "rightWrist"], ["leftHip", "leftKnee", "leftAnkle"], ["rightHip", "rightKnee", "rightAnkle"],
    ]);
    expect(MODEL_INPUT_JOINT_GROUPS.flatMap(g => [...g.joints])).toEqual(CANONICAL_BODY_JOINTS);
    expect(ACTION_DIAGNOSTIC_JOINT_GROUPS.map(g => [...g.joints])).toEqual([
      ["leftShoulder", "leftElbow", "leftWrist", "rightShoulder", "rightElbow", "rightWrist"],
      ["pelvis", "leftHip", "rightHip", "leftKnee", "rightKnee", "leftAnkle", "rightAnkle"],
    ]);
  });

  it("sums deterministic 3D displacements in the preprocessed coordinate units", () => {
    const w = window(), j = BODY_JOINT_INDEX.leftWrist;
    w.tensors.mask.fill(0);
    const points = [[0, 0, 0], [3, 4, 0], [3, 4, 12]];
    points.forEach((p, t) => { w.tensors.positions.set(p, (t * 15 + j) * 3); w.tensors.mask[t * 15 + j] = 1; });
    const before = structuredClone(w.tensors);
    const summary = summarizeBodyWindow(w);
    expect(summary.joints.leftWrist).toEqual({ validTimesteps: 3, adjacentValidPairs: 2, movement: 17 });
    expect(summarizeBodyWindow(w)).toEqual(summary);
    expect(w.tensors).toEqual(before);
  });

  it("never counts displacement into, out of or across missing timesteps", () => {
    const w = window(), j = BODY_JOINT_INDEX.leftAnkle;
    w.tensors.mask.fill(0);
    for (const [t, x] of [[0, 0], [1, 1], [3, 1000], [4, 1002]]) {
      w.tensors.positions.set([x, 0, 0], (t * 15 + j) * 3);
      w.tensors.mask[t * 15 + j] = 1;
    }
    expect(summarizeBodyWindow(w).joints.leftAnkle).toEqual({ validTimesteps: 4, adjacentValidPairs: 2, movement: 3 });
    w.tensors.mask[1 * 15 + j] = 0;
    w.tensors.mask[4 * 15 + j] = 0;
    expect(summarizeBodyWindow(w).joints.leftAnkle).toEqual({ validTimesteps: 2, adjacentValidPairs: 0, movement: null });
  });

  it("uses root's own mask and coordinates for root movement", () => {
    const w = window();
    w.tensors.rootMask.fill(0); w.tensors.rootMask[0] = 1; w.tensors.rootMask[1] = 1;
    w.tensors.root.set([0, 0, 0, 0, 0, 2]);
    expect(summarizeBodyWindow(w).root).toEqual({ validTimesteps: 2, adjacentValidPairs: 1, movement: 2 });
  });

  it("snapshots scalar diagnostics, retaining no references to mutable input tensors", () => {
    const w = window(), snapshot = summarizeBodyWindow(w), saved = structuredClone(snapshot);
    w.tensors.mask.fill(0); w.tensors.positions.fill(999); w.tensors.rootMask.fill(0); w.normalization.scale = 99;
    expect(snapshot).toEqual(saved);
    expect(summarizeBodyWindow(w)).not.toEqual(saved);
  });
});

describe("source image bounds are distinct from model validity", () => {
  it("uses finite unmirrored image coordinates, including image boundaries, independently of confidence", () => {
    const body = rawBody();
    body.keypoints.leftAnkle.image = { x: 0, y: 1 };
    body.keypoints.leftAnkle.confidence = .1;
    body.keypoints.rightAnkle.image = { x: .5, y: 1.01 };
    body.keypoints.leftWrist.image = { x: -.01, y: .5 };
    body.keypoints.rightWrist.image = { x: NaN, y: .5 };
    const snapshot = snapshotBodySource(rawFrame(1234, { body }));
    expect(snapshot.timestampMs).toBe(1234);
    expect(snapshot.joints.leftAnkle).toEqual({ inFrame: true, confidence: .1 });
    expect(snapshot.joints.rightAnkle.inFrame).toBe(false);
    expect(snapshot.joints.leftWrist.inFrame).toBe(false);
    expect(snapshot.joints.rightWrist.inFrame).toBeNull();
    body.keypoints.leftAnkle.image.y = 2; body.keypoints.leftAnkle.confidence = 0;
    expect(snapshot.joints.leftAnkle).toEqual({ inFrame: true, confidence: .1 });
  });
  it("does not invent image information when no body source exists", () => {
    const snapshot = snapshotBodySource(rawFrame(0, { body: null }));
    expect(Object.values(snapshot.joints).every(x => x.inFrame === null && x.confidence === null)).toBe(true);
  });
});
