/** CanonicalHand preprocessing: palm frame, handedness canonicalization, orientation, body-relative wrist. */
import { describe, expect, it } from "vitest";
import type { Vec3 } from "@/math/types";
import { BODY_JOINT_INDEX } from "@/perception/canonical/canonicalBodySpec";
import { HAND_JOINT_INDEX as H } from "@/perception/canonical/canonicalHandSpec";
import { canonicalizeHandShape, normalizeHandFrame } from "@/perception/preprocessing/handNormalization";
import { buildBodyWindow, buildHandWindow } from "@/perception/windows";
import {
  bodyFrames,
  compose,
  handFrame,
  mirrorPoint,
  pitch,
  placeHand,
  rightHandLocal,
  roll,
  scaleBy,
  STANDING,
  yaw,
} from "./builders";

const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;
const len = (a: Vec3) => Math.sqrt(dot(a, a));
const closeVecs = (a: Vec3[], b: Vec3[], eps = 1e-9) =>
  a.forEach((p, i) => {
    expect(Math.abs(p.x - b[i].x)).toBeLessThan(eps);
    expect(Math.abs(p.y - b[i].y)).toBeLessThan(eps);
    expect(Math.abs(p.z - b[i].z)).toBeLessThan(eps);
  });

const RIGHT = placeHand(rightHandLocal(0.9, 0.2), { x: -0.3, y: 0.1, z: 0.25 }, compose(yaw(0.4), pitch(-0.3)));
const shapeR = canonicalizeHandShape(RIGHT, "right")!;

describe("palm frame", () => {
  it("wrist-centred, palm-scale-normalized, middle MCP on +Y", () => {
    expect(shapeR.local[H.wrist]).toEqual({ x: 0, y: 0, z: 0 });
    const m = shapeR.local[H.middleMcp];
    expect(Math.abs(m.x)).toBeLessThan(1e-12);
    expect(Math.abs(m.z)).toBeLessThan(1e-12);
    expect(m.y).toBeGreaterThan(0);
    const d = (i: number) => len({ x: RIGHT[i].x - RIGHT[0].x, y: RIGHT[i].y - RIGHT[0].y, z: RIGHT[i].z - RIGHT[0].z });
    expect(shapeR.palmScale).toBeCloseTo((d(H.indexMcp) + d(H.middleMcp) + d(H.ringMcp) + d(H.pinkyMcp)) / 4, 14);
    // mean MCP distance in local units is 1 by construction
    const mcpMean = [H.indexMcp, H.middleMcp, H.ringMcp, H.pinkyMcp].map((i) => len(shapeR.local[i])).reduce((a, b) => a + b) / 4;
    expect(mcpMean).toBeCloseTo(1, 12);
  });

  it("basis is orthonormal and right-handed (proper rotation)", () => {
    const { xAxis: x, yAxis: y, zAxis: z } = shapeR;
    for (const v of [x, y, z]) expect(len(v)).toBeCloseTo(1, 14);
    expect(dot(x, y)).toBeCloseTo(0, 14);
    expect(dot(x, z)).toBeCloseTo(0, 14);
    expect(dot(y, z)).toBeCloseTo(0, 14);
    const det = x.x * (y.y * z.z - y.z * z.y) - x.y * (y.x * z.z - y.z * z.x) + x.z * (y.x * z.y - y.y * z.x);
    expect(det).toBeCloseTo(1, 12);
  });

  it("index side is +X, curled fingers bend toward +Z (z = palm normal, out of the palm)", () => {
    expect(shapeR.local[H.indexMcp].x).toBeGreaterThan(0);
    expect(shapeR.local[H.pinkyMcp].x).toBeLessThan(0);
    expect(shapeR.local[H.middleTip].z).toBeGreaterThan(0.3);
  });

  it("local shape is invariant to hand position, rotation and size; orientation is not", () => {
    const moved = placeHand(rightHandLocal(0.9, 0.2), { x: 0.5, y: -0.2, z: 0.1 }, compose(roll(2.1), yaw(-1.2), scaleBy(1.15)));
    const s = canonicalizeHandShape(moved, "right")!;
    closeVecs(s.local, shapeR.local, 1e-12);
    expect(Math.abs(s.yAxis.y - shapeR.yAxis.y)).toBeGreaterThan(0.1);
  });

  it("degenerate / non-finite geometry is rejected (handMask 0), never guessed", () => {
    const collapsed = RIGHT.map(() => ({ x: 0.1, y: 0.1, z: 0.1 }));
    expect(canonicalizeHandShape(collapsed, "right")).toBeNull();
    const noSpread = RIGHT.map((p) => ({ ...p }));
    noSpread[H.indexMcp] = { ...noSpread[H.middleMcp] };
    noSpread[H.pinkyMcp] = { ...noSpread[H.middleMcp] };
    expect(canonicalizeHandShape(noSpread, "right")).toBeNull();
    const nan = RIGHT.map((p) => ({ ...p }));
    nan[7] = { x: NaN, y: 0, z: 0 };
    expect(canonicalizeHandShape(nan, "right")).toBeNull();
    expect(canonicalizeHandShape(RIGHT.slice(0, 20), "right")).toBeNull();
    const out = normalizeHandFrame(handFrame(0, { joints: collapsed }));
    expect(out.handMask[0]).toBe(0);
    expect(Array.from(out.local).every((v) => v === 0)).toBe(true);
  });
});

describe("handedness canonicalization (left → right by reflection)", () => {
  const LEFT = RIGHT.map(mirrorPoint); // the anatomically mirrored LEFT hand

  it("a left hand and its mirror-image right hand give IDENTICAL shape and orientation", () => {
    const l = canonicalizeHandShape(LEFT, "left")!;
    closeVecs(l.local, shapeR.local, 1e-15);
    closeVecs([l.xAxis, l.yAxis], [shapeR.xAxis, shapeR.yAxis], 1e-15);
    const fr = normalizeHandFrame(handFrame(0, { joints: RIGHT, side: "right" }));
    const fl = normalizeHandFrame(handFrame(0, { joints: LEFT, side: "left" }));
    expect(Array.from(fl.local)).toEqual(Array.from(fr.local));
    expect(Array.from(fl.orientation)).toEqual(Array.from(fr.orientation));
  });

  it("chirality is preserved: labelling a right hand as left flips the palm-normal coordinate", () => {
    const wrong = canonicalizeHandShape(RIGHT, "left")!;
    wrong.local.forEach((p, i) => {
      expect(p.x).toBeCloseTo(shapeR.local[i].x, 12);
      expect(p.y).toBeCloseTo(shapeR.local[i].y, 12);
      expect(p.z).toBeCloseTo(-shapeR.local[i].z, 12);
    });
  });
});

describe("global orientation (6D = palm x/y axes in camera axes)", () => {
  it("is two orthonormal 3-vectors; z is recoverable as x × y", () => {
    const o = normalizeHandFrame(handFrame(0, { joints: RIGHT })).orientation;
    const x = { x: o[0], y: o[1], z: o[2] };
    const y = { x: o[3], y: o[4], z: o[5] };
    expect(len(x)).toBeCloseTo(1, 6);
    expect(len(y)).toBeCloseTo(1, 6);
    expect(dot(x, y)).toBeCloseTo(0, 6);
  });

  it("the same fist turned upside down (180° about its long axis) has the same local shape but opposite orientation", () => {
    // e.g. a closed hand with the thumb extended pointing up vs. down — geometry only, no labels.
    const fist = rightHandLocal(1.4, -0.6);
    // index side up (+Y), fingers toward the camera (+Z)
    const pose = compose(roll(Math.PI / 2), yaw(Math.PI / 2));
    const upward = placeHand(fist, { x: -0.2, y: 0.2, z: 0.3 }, pose);
    const flipAxis = (p: Vec3) => {
      // 180° about the wrist→middle-MCP axis of this hand
      const a = fist[H.middleMcp];
      const n = len(a);
      const u = { x: a.x / n, y: a.y / n, z: a.z / n };
      const k = 2 * dot(p, u);
      return { x: k * u.x - p.x, y: k * u.y - p.y, z: k * u.z - p.z };
    };
    const downward = placeHand(fist.map(flipAxis), { x: -0.2, y: 0.2, z: 0.3 }, pose);
    const a = canonicalizeHandShape(upward, "right")!;
    const b = canonicalizeHandShape(downward, "right")!;
    closeVecs(a.local, b.local, 1e-12); // shape alone cannot tell them apart…
    expect(a.xAxis.y).toBeGreaterThan(0.9); // …the orientation can: index side up
    expect(b.xAxis.y).toBeLessThan(-0.9); // index side down
    expect(a.yAxis.z).toBeCloseTo(b.yAxis.z, 12); // same pointing direction
  });
});

describe("temporal hand window + body-relative wrist", () => {
  const T = 4;
  const spec = { length: T, stride: 1 };
  const body = buildBodyWindow(bodyFrames(T, 0, { transform: yaw(0.5) }), 0, T - 1, spec)!;
  const rightWristBody = yaw(0.5)(STANDING.rightWrist);
  const leftWristBody = yaw(0.5)(STANDING.leftWrist);
  const handsAt = (w: Vec3, side: "left" | "right", o: Partial<Parameters<typeof handFrame>[1]> = {}) =>
    Array.from({ length: T }, (_, i) =>
      handFrame((i * 1000) / 30, {
        side,
        joints: side === "right" ? placeHand(rightHandLocal(), w) : placeHand(rightHandLocal(), mirrorPoint({ x: 0, y: 0, z: 0 })).map((p) => ({ x: -p.x + w.x, y: p.y + w.y, z: p.z + w.z })),
        ...o,
      }),
    );
  const bodyWrist = (j: number) => Array.from(body.tensors.positions.subarray(j * 3, j * 3 + 3));

  it("wrist channel equals the body tensor's wrist when the hand sits on it (same normalization)", () => {
    const w = buildHandWindow(handsAt(rightWristBody, "right"), "right", 0, T - 1, spec, body)!;
    expect(Array.from(w.tensors.wristMask)).toEqual([1, 1, 1, 1]);
    expect(Array.from(w.tensors.handMask)).toEqual([1, 1, 1, 1]);
    Array.from(w.tensors.wrist.subarray(0, 3)).forEach((v, i) => expect(v).toBeCloseTo(bodyWrist(BODY_JOINT_INDEX.rightWrist)[i], 6));
    expect(w.fill).toBe(1);
  });

  it("left hand wrist is mirrored across the body's sagittal plane (left/right symmetric placement)", () => {
    const w = buildHandWindow(handsAt(leftWristBody, "left"), "left", 0, T - 1, spec, body)!;
    const lw = bodyWrist(BODY_JOINT_INDEX.leftWrist);
    const rw = bodyWrist(BODY_JOINT_INDEX.rightWrist);
    const v = Array.from(w.tensors.wrist.subarray(0, 3));
    expect(v[0]).toBeCloseTo(-lw[0], 6);
    expect(v[1]).toBeCloseTo(lw[1], 6);
    expect(v[0]).toBeCloseTo(rw[0], 6); // symmetric standing pose → same as the right wrist
  });

  it("no body relation → wristMask 0 (shape/orientation still available)", () => {
    const noBody = buildHandWindow(handsAt(rightWristBody, "right"), "right", 0, T - 1, spec, null)!;
    expect(Array.from(noBody.tensors.wristMask)).toEqual([0, 0, 0, 0]);
    expect(Array.from(noBody.tensors.handMask)).toEqual([1, 1, 1, 1]);
    expect(Array.from(noBody.tensors.wrist).every((v) => v === 0)).toBe(true);
    const unplaced = buildHandWindow(handsAt(rightWristBody, "right", { placed: false }), "right", 0, T - 1, spec, body)!;
    expect(Array.from(unplaced.tensors.wristMask)).toEqual([0, 0, 0, 0]);
    const unusableBody = buildBodyWindow(bodyFrames(T, 0, { invalid: ["leftShoulder", "shoulderCenter"] }), 0, T - 1, spec)!;
    expect(unusableBody.normalization.usable).toBe(false);
    const w = buildHandWindow(handsAt(rightWristBody, "right"), "right", 0, T - 1, spec, unusableBody)!;
    expect(Array.from(w.tensors.wristMask)).toEqual([0, 0, 0, 0]);
  });

  it("refuses a body window covering different timesteps", () => {
    expect(() => buildHandWindow(handsAt(rightWristBody, "right"), "right", 0, T, spec, body)).toThrow(/different timesteps/);
  });

  it("missing hand timesteps are masked (hand and wrist)", () => {
    const frames = handsAt(rightWristBody, "right");
    frames[1] = handFrame(frames[1].timestampMs, { joints: null });
    frames[2] = handFrame(frames[2].timestampMs, { joints: null });
    frames[3] = handFrame(frames[3].timestampMs, { joints: null });
    const w = buildHandWindow(frames, "right", 0, T - 1, spec, body)!;
    expect(Array.from(w.tensors.handMask)).toEqual([1, 0, 0, 0]); // no extrapolation after the last hand
    expect(Array.from(w.tensors.wristMask)).toEqual([1, 0, 0, 0]);
    expect(w.fill).toBe(0.25);
  });
});
