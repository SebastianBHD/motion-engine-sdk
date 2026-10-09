/** Body window normalization: invariances, what is NOT normalized, masks and root motion. */
import { describe, expect, it } from "vitest";
import { BODY_JOINT_INDEX as J, CANONICAL_BODY_JOINTS } from "@/perception/canonical/canonicalBodySpec";
import { computeBodyNormalization, normalizeBodyWindow } from "@/perception/preprocessing/bodyNormalization";
import { median } from "@/perception/preprocessing/numeric";
import { buildBodyWindow } from "@/perception/windows";
import { bodyFrame, bodyFrames, compose, nest, pitch, roll, scaleBy, STANDING, translateBy, yaw } from "./builders";

const T = 5;
const spec = { length: T, stride: 1 };
const win = (frames: ReturnType<typeof bodyFrames>) => buildBodyWindow(frames, frames[0].timestampMs, T - 1, spec)!;
const pos = (w: ReturnType<typeof win>, t: number, j: number) =>
  Array.from(w.tensors.positions.subarray((t * 15 + j) * 3, (t * 15 + j) * 3 + 3));
const expectClose = (a: Float32Array, b: Float32Array, eps = 2e-6) => {
  expect(a.length).toBe(b.length);
  a.forEach((v, i) => expect(Math.abs(v - b[i])).toBeLessThan(eps));
};

const reference = win(bodyFrames(T));

describe("body normalization — invariances", () => {
  it("reference: shoulderCenter origin, shoulder-width units, shoulders on ±X", () => {
    expect(reference.normalization).toMatchObject({ usable: true, reason: "ok", yawEstimated: true, scaleSampleCount: T });
    expect(reference.normalization.scale).toBeCloseTo(0.36, 12);
    expect(pos(reference, 0, J.shoulderCenter)).toEqual([0, 0, 0]);
    const ls = pos(reference, 0, J.leftShoulder);
    expect(ls[0]).toBeCloseTo(0.5, 6);
    expect(ls[1]).toBeCloseTo(0, 6);
    expect(pos(reference, 0, J.pelvis)[1]).toBeCloseTo(-0.5 / 0.36, 5); // pelvis below origin
    expect(Array.from(reference.tensors.mask).every((m) => m === 1)).toBe(true);
  });

  it("translation invariant (local pose)", () => {
    const w = win(bodyFrames(T, 0, { transform: translateBy({ x: 1.3, y: -0.4, z: 2.2 }) }));
    expectClose(w.tensors.positions, reference.tensors.positions);
  });

  it("scale invariant (a 1.25× person)", () => {
    const w = win(bodyFrames(T, 0, { transform: scaleBy(1.25) }));
    expect(w.normalization.scale).toBeCloseTo(0.45, 12);
    expectClose(w.tensors.positions, reference.tensors.positions);
  });

  it.each([35, -60, 120, 179])("yaw invariant (body turned %i°), yaw recovered", (deg) => {
    const rad = (deg * Math.PI) / 180;
    const w = win(bodyFrames(T, 0, { transform: yaw(rad) }));
    expect(w.normalization.yawRad).toBeCloseTo(-rad, 10);
    expectClose(w.tensors.positions, reference.tensors.positions);
  });

  it("pitch (bow) and roll (lean) are NOT normalized away", () => {
    for (const tf of [pitch(0.5), roll(0.3)]) {
      const w = win(bodyFrames(T, 0, { transform: tf }));
      const headRef = pos(reference, 0, J.head);
      const head = pos(w, 0, J.head);
      expect(Math.hypot(head[0] - headRef[0], head[1] - headRef[1], head[2] - headRef[2])).toBeGreaterThan(0.1);
    }
    const bow = win(bodyFrames(T, 0, { transform: pitch(0.5) }));
    expect(pos(bow, 0, J.pelvis)[2]).toBeLessThan(-0.5); // hips behind the shoulders
  });

  it("combined similarity transform + global offset: still identical", () => {
    const tf = compose(scaleBy(0.9), yaw(0.7), translateBy({ x: -2, y: 0.3, z: 5 }));
    const w = win(bodyFrames(T, 0, { transform: tf }));
    expectClose(w.tensors.positions, reference.tensors.positions);
  });
});

describe("body normalization — masks", () => {
  it("missing joints: mask 0 AND value 0 (never a fake joint at the origin)", () => {
    const w = win(bodyFrames(T, 0, { invalid: ["leftElbow", "leftWrist"] }));
    for (let t = 0; t < T; t++) {
      expect(w.tensors.mask[t * 15 + J.leftElbow]).toBe(0);
      expect(pos(w, t, J.leftElbow)).toEqual([0, 0, 0]);
      expect(w.tensors.mask[t * 15 + J.rightElbow]).toBe(1);
    }
  });

  it("invalid positions never leak, even when non-finite", () => {
    const frames = bodyFrames(T, 0, { invalid: ["leftKnee"] });
    frames.forEach((f) => (f.joints[J.leftKnee].position = { x: NaN, y: Infinity, z: 1e9 }));
    const w = win(frames);
    expect(Array.from(w.tensors.positions).every(Number.isFinite)).toBe(true);
  });

  it("upper-body only: legs and pelvis masked, arms/head intact, window usable", () => {
    const legs = ["pelvis", "leftHip", "leftKnee", "leftAnkle", "rightHip", "rightKnee", "rightAnkle"] as const;
    const w = win(bodyFrames(T, 0, { invalid: [...legs], translation: null }));
    expect(w.normalization.usable).toBe(true);
    const row = Array.from(w.tensors.mask.subarray(0, 15));
    CANONICAL_BODY_JOINTS.forEach((name, j) => expect(row[j]).toBe((legs as readonly string[]).includes(name) ? 0 : 1));
    expectClose(w.tensors.positions.subarray(J.head * 3, J.head * 3 + 3), reference.tensors.positions.subarray(J.head * 3, J.head * 3 + 3));
    expect(Array.from(w.tensors.rootMask)).toEqual([0, 0, 0, 0, 0]);
  });

  it("a timestep without a valid shoulderCenter is fully masked (no local frame)", () => {
    const frames = bodyFrames(T, 0, (i) => (i === 2 ? { invalid: ["rightShoulder", "shoulderCenter"] } : {}));
    const direct = normalizeBodyWindow(frames); // already on the grid: no resampling
    expect(Array.from(direct.mask.subarray(2 * 15, 3 * 15)).every((m) => m === 0)).toBe(true);
    expect(direct.normalization.origins[2]).toBeNull();
    // Through the window pipeline, the single 33 ms dropout is bridged by the resampler instead.
    expect(win(frames).fill).toBe(1);
  });

  it("too few valid shoulder samples → window unusable, everything masked", () => {
    const w = win(bodyFrames(T, 0, (i) => (i < 3 ? { invalid: ["leftShoulder", "shoulderCenter"] } : {})));
    expect(w.normalization).toMatchObject({ usable: false, reason: "insufficientScaleSamples", scaleSampleCount: 2 });
    expect(Array.from(w.tensors.mask).every((m) => m === 0)).toBe(true);
    expect(Array.from(w.tensors.positions).every((v) => v === 0)).toBe(true);
    expect(w.fill).toBe(0);
  });

  it("implausible shoulder widths are not scale samples", () => {
    const tiny = { leftShoulder: { x: 0.05, y: 0.5, z: 0 }, rightShoulder: { x: -0.05, y: 0.5, z: 0 } };
    const n = computeBodyNormalization(bodyFrames(4, 0, (i) => (i === 0 ? { pose: tiny } : {})));
    expect(n.scaleSampleCount).toBe(3);
    expect(n.scale).toBeCloseTo(0.36, 12);
  });

  it("vertical shoulder line (lying on the side): yaw undefined → identity, flagged", () => {
    const n = computeBodyNormalization(bodyFrames(3, 0, { transform: roll(Math.PI / 2) }));
    expect(n).toMatchObject({ usable: true, yawEstimated: false, yawCos: 1, yawSin: 0 });
  });

  it("median uses the mean of the two middle values for even counts", () => {
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(median([5, 1, 3])).toBe(3);
  });
});

describe("body normalization — root / global motion", () => {
  const jump = (i: number) => ({ translation: { x: 0.4, y: 0.9 + [0, 0.1, 0.25, 0.1, 0][i], z: -2.5 } });

  it("local pose is unchanged by a jump; the root channel carries it (mean-centred, in shoulder widths)", () => {
    const w = win(bodyFrames(T, 0, jump));
    expectClose(w.tensors.positions, reference.tensors.positions);
    const ys = nest(w.tensors.root, [T, 3]) as number[][];
    const mean = 0.09;
    [0, 0.1, 0.25, 0.1, 0].forEach((dy, t) => expect(ys[t][1]).toBeCloseTo((dy - mean) / 0.36, 6));
    expect(Array.from(w.tensors.rootMask)).toEqual([1, 1, 1, 1, 1]);
    expect(Array.from(reference.tensors.root).every((v) => Math.abs(v) < 1e-12)).toBe(true); // standing still
  });

  it("root is invariant to camera placement and person scale, and yaw-aligned with the pose", () => {
    const moveX = (i: number) => ({ translation: { x: 0.1 * i, y: 1, z: -3 } });
    const base = win(bodyFrames(T, 0, moveX));
    // Same motion seen with a turned person: root expressed along the person's own shoulder axis.
    const turned = win(
      bodyFrames(T, 0, (i) => ({ transform: yaw(0.6), translation: yaw(0.6)({ x: 0.1 * i, y: 1, z: -3 }) })),
    );
    expectClose(turned.tensors.root, base.tensors.root);
    const bigger = win(
      bodyFrames(T, 0, (i) => ({ transform: scaleBy(1.5), translation: { x: 0.15 * i + 7, y: 1.5, z: -3 } })),
    );
    expectClose(bigger.tensors.root, base.tensors.root);
  });

  it("invalid translation → rootMask 0 at that timestep; fewer than 2 valid samples → no root at all", () => {
    const w = normalizeBodyWindow(bodyFrames(T, 0, (i) => (i === 1 ? { translation: null } : {})));
    expect(Array.from(w.rootMask)).toEqual([1, 0, 1, 1, 1]);
    expect(Array.from(w.root.subarray(3, 6))).toEqual([0, 0, 0]);
    const lone = normalizeBodyWindow(bodyFrames(T, 0, (i) => (i === 3 ? {} : { translation: null })));
    expect(Array.from(lone.rootMask)).toEqual([0, 0, 0, 0, 0]);
  });

  it("outputs are float32 and deterministic", () => {
    const a = normalizeBodyWindow(bodyFrames(T, 0, jump));
    const b = normalizeBodyWindow(bodyFrames(T, 0, jump));
    expect(a.positions).toBeInstanceOf(Float32Array);
    expect(Buffer.from(a.positions.buffer).equals(Buffer.from(b.positions.buffer))).toBe(true);
    expect(Buffer.from(a.root.buffer).equals(Buffer.from(b.root.buffer))).toBe(true);
    expect(bodyFrame(0).joints).toHaveLength(15);
    expect(STANDING.pelvis).toEqual({ x: 0, y: 0, z: 0 });
  });
});
