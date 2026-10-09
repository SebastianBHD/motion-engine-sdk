/**
 * Hand-gesture 2D foundation: CanonicalHand2D contract, shared validity, R1 preprocessing,
 * the static feature vector F, and the deterministic mirror / anisotropic transforms.
 */
import { describe, expect, it } from "vitest";
import { canonicalHand2D, canonicalHand2DFrame, HAND_2D, hand2DPalmScale } from "@/perception/canonical/canonicalHand2D";
import { mirrorCanonicalHand2DFrame, scaleCanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2DTransforms";
import { CANONICAL_HAND_JOINTS, CANONICAL_HAND_JOINT_COUNT } from "@/perception/canonical/canonicalHandSpec";
import {
  buildHandGestureStaticFeatures,
  HAND_GESTURE_FEATURE_LAYOUT,
  HAND_GESTURE_FEATURE_NAMES,
  HAND_GESTURE_FEATURE_SIZE,
} from "@/perception/handGestures/model/hand2DFeatures";
import { normalizeHand2D } from "@/perception/handGestures/model/hand2DNormalization";
import { HAND_GESTURE_2D_CONTRACT_VERSIONS, HAND_SCHEMA_VERSION } from "@/perception/versions";
import { HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import { expectClose, frameOf, imageHand, pairBlock, scaleAbout, slotBlock, translate } from "./hand2DBuilders";

const F = (...hands: ReturnType<typeof imageHand>[]) => buildHandGestureStaticFeatures(frameOf(...hands)).features;
const base = () => imageHand({ wrist: { x: 0.4, y: 0.6 }, size: 0.06, angleDeg: 20 });

describe("A. joint contract", () => {
  it("reuses the 21-name canonical order; the tracker maps by the same names", () => {
    expect(CANONICAL_HAND_JOINT_COUNT).toBe(21);
    expect([...HAND_KEYPOINT_NAMES]).toEqual([...CANONICAL_HAND_JOINTS]);
  });

  it("feature names follow the canonical order and contain no numeric landmark indices", () => {
    expect(HAND_GESTURE_FEATURE_NAMES).toHaveLength(HAND_GESTURE_FEATURE_SIZE);
    expect(HAND_GESTURE_FEATURE_NAMES.slice(0, 4)).toEqual(["A.shape.thumbCmc.x", "A.shape.thumbCmc.y", "A.shape.thumbMcp.x", "A.shape.thumbMcp.y"]);
    expect(HAND_GESTURE_FEATURE_NAMES.some((n) => /\d/.test(n))).toBe(false);
  });

  it("has its own versions, distinct from the 3D hand schema", () => {
    expect(HAND_GESTURE_2D_CONTRACT_VERSIONS).toEqual({ hand2DSchemaVersion: 1, hand2DPreprocessingVersion: 1, handGestureFeaturesVersion: 1 });
    expect(HAND_SCHEMA_VERSION).toBe(1); // unchanged 3D contract
  });
});

describe("J. static vector layout (F = 92, float32)", () => {
  it("block arithmetic: 40 shape + 2 orientation + 1 mask = 43 per slot; 2 slots + 6 pair = 92", () => {
    const L = HAND_GESTURE_FEATURE_LAYOUT;
    expect(L.slotSize).toBe(43);
    expect(L.pairSize).toBe(6);
    expect(L.size).toBe(92);
    expect([L.slotA.shape, L.slotA.orientation, L.slotA.mask]).toEqual([0, 40, 42]);
    expect([L.slotB.shape, L.slotB.orientation, L.slotB.mask]).toEqual([43, 83, 85]);
    expect([L.pair.relWrist, L.pair.logScaleRatio, L.pair.relOrient, L.pair.mask]).toEqual([86, 88, 89, 91]);
    const n = HAND_GESTURE_FEATURE_NAMES;
    expect([n[40], n[41], n[42], n[43], n[85], n[86], n[88], n[89], n[90], n[91]]).toEqual([
      "A.orientation.x", "A.orientation.y", "A.mask", "B.shape.thumbCmc.x", "B.mask",
      "pair.relWrist.x", "pair.logScaleRatio", "pair.relOrient.cos", "pair.relOrient.sin", "pair.mask",
    ]);
  });

  it("is a deterministic Float32Array in exactly the documented order", () => {
    const hand = base();
    const { features } = buildHandGestureStaticFeatures(frameOf(hand));
    expect(features).toBeInstanceOf(Float32Array);
    expect(features).toHaveLength(92);
    const again = buildHandGestureStaticFeatures(frameOf(hand)).features;
    expect(Buffer.from(again.buffer)).toEqual(Buffer.from(features.buffer));
    const shape = normalizeHand2D(canonicalHand2D(hand))!;
    expect(Array.from(features.subarray(0, 40))).toEqual(Array.from(new Float32Array(shape.local.flatMap((p) => [p.x, p.y]))));
    expect(Array.from(features.subarray(40, 43))).toEqual(Array.from(new Float32Array([shape.orientation.x, shape.orientation.y, 1])));
    expect(Array.from(features.subarray(43))).toEqual(new Array(49).fill(0));
  });
});

describe("R1 single hand", () => {
  it("D. translation leaves shape and orientation unchanged", () => {
    expectClose(F(translate(base(), 0.31, -0.27)), F(base()));
  });

  it("E. uniform scale about the wrist (and any point) leaves shape and orientation unchanged", () => {
    const h = base();
    expectClose(F(scaleAbout(h, h[0], 2.5)), F(h));
    expectClose(F(scaleAbout(h, { x: 0.1, y: 0.9 }, 0.3)), F(h));
  });

  it("F. rotation leaves the local shape unchanged and rotates the image orientation by the same angle", () => {
    const w = { x: 0.5, y: 0.5 };
    const up = F(imageHand({ wrist: w }));
    for (const deg of [37, 90, -125, 180]) {
      const rot = F(imageHand({ wrist: w, angleDeg: deg }));
      expectClose(slotBlock(rot, "A").shape, slotBlock(up, "A").shape);
      const a = (deg * Math.PI) / 180; // upright o = (0, −1); clockwise on screen by `a` → (sin a, −cos a)
      expectClose(slotBlock(rot, "A").orientation, [Math.sin(a), -Math.cos(a)]);
    }
  });

  it("the palm frame puts wrist→middle MCP on local +y and image-right on local +x for an upright hand", () => {
    const shape = normalizeHand2D(canonicalHand2D(imageHand({ wrist: { x: 0.5, y: 0.5 } })))!;
    const middleMcp = shape.local[CANONICAL_HAND_JOINTS.indexOf("middleMcp") - 1];
    expect(middleMcp.x).toBeCloseTo(0, 12);
    expect(middleMcp.y).toBeGreaterThan(0);
    const pinkyMcp = shape.local[CANONICAL_HAND_JOINTS.indexOf("pinkyMcp") - 1]; // image x = +0.38 units
    expect(pinkyMcp.x).toBeGreaterThan(0);
    expect(shape.orientation.x).toBeCloseTo(0, 12);
    expect(shape.orientation.y).toBeCloseTo(-1, 12);
  });

  it("a raised-thumb pose and the same pose upside down share the local shape but not the orientation", () => {
    const up = F(imageHand({ wrist: { x: 0.5, y: 0.6 }, pose: "thumbRaised" }));
    const down = F(imageHand({ wrist: { x: 0.5, y: 0.4 }, pose: "thumbRaised", angleDeg: 180 }));
    expectClose(slotBlock(down, "A").shape, slotBlock(up, "A").shape);
    expectClose(slotBlock(up, "A").orientation, [0, -1]);
    expectClose(slotBlock(down, "A").orientation, [0, 1]);
  });

  it("a single valid hand always goes to slot A", () => {
    for (const x of [0.05, 0.5, 0.95]) {
      const f = F(imageHand({ wrist: { x, y: 0.5 } }));
      expect([slotBlock(f, "A").mask, slotBlock(f, "B").mask, f[HAND_GESTURE_FEATURE_LAYOUT.pair.mask]]).toEqual([1, 0, 0]);
    }
  });
});

describe("H. two hands", () => {
  const A = () => imageHand({ wrist: { x: 0.3, y: 0.5 }, size: 0.05 });
  const B = () => imageHand({ wrist: { x: 0.6, y: 0.55 }, size: 0.1, angleDeg: 90 });

  it("orders slots by wrist image x regardless of input order", () => {
    expect(Array.from(F(B(), A()))).toEqual(Array.from(F(A(), B())));
    const { slotHandIndices } = buildHandGestureStaticFeatures(frameOf(B(), A()));
    expect(slotHandIndices).toEqual([1, 0]);
  });

  it("computes relative wrist, log scale ratio, relative orientation and pair mask", () => {
    const sA = hand2DPalmScale(A());
    const sB = hand2DPalmScale(B());
    expect(sB / sA).toBeCloseTo(2, 12);
    const sMean = (sA + sB) / 2;
    // oA = (0, −1); oB = upright rotated 90° clockwise on screen = (1, 0): cos 0, sin +1.
    expectClose(pairBlock(F(A(), B())), [0.3 / sMean, 0.05 / sMean, Math.log(2), 0, 1, 1]);
  });

  it("each slot uses the single-hand representation of its own hand", () => {
    const f = F(A(), B());
    expect(slotBlock(f, "A")).toEqual(slotBlock(F(A()), "A"));
    expectClose(slotBlock(f, "B").shape, slotBlock(F(B()), "A").shape, 0);
  });

  it("equal wrist x: smaller wrist y first, then input order", () => {
    const top = imageHand({ wrist: { x: 0.5, y: 0.3 } });
    const bottom = imageHand({ wrist: { x: 0.5, y: 0.7 }, size: 0.08 });
    expect(buildHandGestureStaticFeatures(frameOf(bottom, top)).slotHandIndices).toEqual([1, 0]);
  });

  it("a missing second hand is not invented: one invalid hand → valid hand in A, B and pair zero", () => {
    const broken = A().map((p, i) => (i === 3 ? { x: Number.NaN, y: p.y } : p));
    const r = buildHandGestureStaticFeatures(frameOf(B(), broken));
    expect(r.invalidHands).toBe(1);
    expect(Array.from(r.features)).toEqual(Array.from(F(B())));
    expect(pairBlock(r.features)).toEqual([0, 0, 0, 0, 0, 0]);
  });

  it("refuses more than two hands", () => {
    expect(() => canonicalHand2DFrame("x", [A(), B(), A()].map(canonicalHand2D))).toThrow(/max 2/);
  });
});

describe("I. shared validity rule (image-only)", () => {
  const reason = (pts: ReturnType<typeof imageHand>) => canonicalHand2D(pts).invalidReason;

  it("rejects NaN, infinity, missing joints, wrong count and degenerate palms", () => {
    const h = base();
    expect(reason(h)).toBeNull();
    expect(reason(h.map((p, i) => (i === 7 ? { x: Number.NaN, y: p.y } : p)))).toBe("nonFinite");
    expect(reason(h.map((p, i) => (i === 7 ? { x: p.x, y: Number.POSITIVE_INFINITY } : p)))).toBe("nonFinite");
    const holey = [...h];
    delete (holey as unknown as Record<number, unknown>)[5];
    expect(reason(holey)).toBe("nonFinite");
    expect(reason(h.slice(0, 20))).toBe("wrongJointCount");
    expect(reason([...h, h[0]])).toBe("wrongJointCount");
    expect(reason(h.map(() => ({ x: 0.5, y: 0.5 })))).toBe("palmScaleDegenerate");
    const collapsedAxis = h.map((p, i) => (CANONICAL_HAND_JOINTS[i] === "middleMcp" ? { ...h[0] } : p));
    expect(reason(collapsedAxis)).toBe("palmAxisDegenerate");
  });

  it("thresholds are the documented constants", () => {
    expect(HAND_2D).toEqual({ MAX_HANDS: 2, MIN_PALM_SCALE: 1e-4, MIN_LONG_AXIS_RATIO: 0.25 });
    const tiny = imageHand({ wrist: { x: 0.5, y: 0.5 }, size: 0.9e-4 }); // palm scale ≈ 0.94e-4
    expect(reason(tiny)).toBe("palmScaleDegenerate");
    expect(reason(imageHand({ wrist: { x: 0.5, y: 0.5 }, size: 2e-4 }))).toBeNull();
  });

  it("accepts and preserves coordinates slightly outside [0, 1] (no clamping)", () => {
    const h = imageHand({ wrist: { x: 1.02, y: 1.05 }, size: 0.05, angleDeg: 200 });
    expect(h.some((p) => p.x > 1 || p.y > 1)).toBe(true);
    const c = canonicalHand2D(h);
    expect(c.valid).toBe(true);
    expect(c.joints).toEqual(h);
  });

  it("invalid hand → all zeros, mask 0", () => {
    const f = F(base().map(() => ({ x: 0.5, y: 0.5 })));
    expect(Array.from(f)).toEqual(new Array(92).fill(0));
  });
});

describe("G. mirror and anisotropic transforms", () => {
  it("mirror is x' = 1 − x, re-validated, and recomputed features flip local x and orientation x", () => {
    const h = base();
    const m = mirrorCanonicalHand2DFrame(frameOf(h));
    expect(m.hands[0].joints).toEqual(h.map((p) => ({ x: 1 - p.x, y: p.y })));
    const a = slotBlock(F(h), "A");
    const b = slotBlock(buildHandGestureStaticFeatures(m).features, "A");
    expectClose(b.shape, a.shape.map((v, i) => (i % 2 === 0 ? -v : v)));
    expectClose(b.orientation, [-a.orientation[0], a.orientation[1]]);
    expectClose(buildHandGestureStaticFeatures(mirrorCanonicalHand2DFrame(m)).features, F(h), 1e-6);
  });

  it("mirror re-orders two-hand slots by the flipped wrists", () => {
    const left = imageHand({ wrist: { x: 0.3, y: 0.5 }, size: 0.05, angleDeg: -15 });
    const right = imageHand({ wrist: { x: 0.7, y: 0.6 }, size: 0.07, angleDeg: 30 });
    const orig = F(left, right);
    const flipped = buildHandGestureStaticFeatures(mirrorCanonicalHand2DFrame(frameOf(left, right)));
    expect(flipped.slotHandIndices).toEqual([1, 0]); // the former right hand is now left in the image
    expectClose(slotBlock(flipped.features, "A").shape, slotBlock(F(right), "A").shape.map((v, i) => (i % 2 === 0 ? -v : v)));
    const [dx, dy, ls, c, s, mask] = pairBlock(orig);
    // mirror + slot swap: dx keeps its sign, dy and ln(sB/sA) flip, cos and sin are unchanged
    expectClose(pairBlock(flipped.features), [dx, -dy, -ls, c, s, mask]);
  });

  it("anisotropic scale: sx = sy is invariant; sx ≠ sy distorts shape but keeps orientation signs; pivot is irrelevant to features", () => {
    const h = base();
    expectClose(buildHandGestureStaticFeatures(scaleCanonicalHand2DFrame(frameOf(h), { sx: 1.7, sy: 1.7 })).features, F(h));
    const stretched = buildHandGestureStaticFeatures(scaleCanonicalHand2DFrame(frameOf(h), { sx: 1, sy: 1.6 })).features;
    expect(Math.max(...slotBlock(stretched, "A").shape.map((v, i) => Math.abs(v - slotBlock(F(h), "A").shape[i])))).toBeGreaterThan(0.01);
    expect(slotBlock(stretched, "A").orientation.map(Math.sign)).toEqual(slotBlock(F(h), "A").orientation.map(Math.sign));
    const two = frameOf(h, imageHand({ wrist: { x: 0.8, y: 0.3 } }));
    expectClose(
      buildHandGestureStaticFeatures(scaleCanonicalHand2DFrame(two, { sx: 0.6, sy: 1.3, pivot: { x: 0, y: 0 } })).features,
      buildHandGestureStaticFeatures(scaleCanonicalHand2DFrame(two, { sx: 0.6, sy: 1.3 })).features,
    );
  });

  it("anisotropic scale rejects non-positive or non-finite factors", () => {
    for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => scaleCanonicalHand2DFrame(frameOf(base()), { sx: bad, sy: 1 })).toThrow(RangeError);
    }
  });
});
