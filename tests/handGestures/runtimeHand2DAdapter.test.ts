/**
 * RuntimeHand2DAdapter (RawTrackingFrame → CanonicalHand2DFrame) on the REAL recorded tracker frames in
 * tests/fixtures/tracker-frames. Parity with the HaGRID dataset path: research/hand-gestures/hagrid/runtimeParity.test.ts.
 */
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { canonicalHand2DFromRawFrame, runtimeSampleId } from "@/perception/adapters/runtimeHand2DAdapter";
import { canonicalHand2D } from "@/perception/canonical/canonicalHand2D";
import { CANONICAL_HAND_JOINTS } from "@/perception/canonical/canonicalHandSpec";
import { buildHandGestureStaticFeatures } from "@/perception/handGestures/model/hand2DFeatures";
import { HandSideTracker } from "@/tracking/HandSideTracker";
import { adaptMediaPipeResults } from "@/tracking/mediapipe/MediaPipeAdapter";
import type { RawHand, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { handResult, syntheticHand } from "../fixtures/mediapipe";

const DIR = path.join(__dirname, "../..", "tests/fixtures/tracker-frames");
const fixtures = readdirSync(DIR)
  .filter((f) => f.endsWith(".raw.json"))
  .sort()
  .map((f) => ({ name: f, raw: JSON.parse(readFileSync(path.join(DIR, f), "utf8")) as RawTrackingFrame }));
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;
const featuresOf = (raw: RawTrackingFrame) => buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(raw)).features;

function shiftedHand(hand: RawHand, dx: number): RawHand {
  const h = clone(hand);
  for (const k of Object.values(h.keypoints)) k.image = { x: k.image.x + dx, y: k.image.y };
  return h;
}

describe("C. runtime mapping on real tracker frames", () => {
  it("there are real fixtures with one hand each", () => {
    expect(fixtures.length).toBeGreaterThanOrEqual(3);
    for (const { raw } of fixtures) expect(raw.hands).toHaveLength(1);
  });

  for (const { name, raw } of fixtures) {
    it(`${name}: maps all 21 named image points exactly, in canonical order`, () => {
      const frame = canonicalHand2DFromRawFrame(raw);
      expect(frame.sampleId).toBe(runtimeSampleId(raw));
      expect(frame.hands).toHaveLength(1);
      const hand = frame.hands[0];
      expect(hand.valid).toBe(true);
      expect(hand.joints).toEqual(CANONICAL_HAND_JOINTS.map((n) => raw.hands[0].keypoints[n].image));
      const f = featuresOf(raw);
      expect(f.every(Number.isFinite)).toBe(true);
      expect([f[42], f[85], f[91]]).toEqual([1, 0, 0]);
    });
  }

  it("ignores anatomical side, classifier handedness, world/depth, confidence, track and tracker quality", () => {
    for (const { raw } of fixtures) {
      const altered = clone(raw);
      const h = altered.hands[0];
      h.side = h.side === "left" ? "right" : "left";
      h.detection = { classifierSide: h.side === "left" ? "right" : "left", classifierScore: 0.01, landmarkConfidenceAvailable: true };
      for (const k of Object.values(h.keypoints)) {
        k.world = { x: 99, y: -99, z: 1234 };
        k.confidence = 0;
      }
      h.quality = { ...h.quality, valid: false, geometryOk: false, tooSmall: true, issues: ["tooSmall"] };
      h.track = { ...h.track, trackId: 999, sideMethod: "conflict", sideSwitched: true };
      altered.body = null;
      altered.image = { width: 1, height: 9999 }; // image size is not part of the 2D contract (no aspect correction)
      expect(canonicalHand2DFromRawFrame(altered).hands).toEqual(canonicalHand2DFromRawFrame(raw).hands);
      expect(Array.from(featuresOf(altered))).toEqual(Array.from(featuresOf(raw)));
    }
  });

  it("two hands: slots follow wrist image x, never the side field or the input order", () => {
    const raw = clone(fixtures[0].raw);
    const original = raw.hands[0];
    const moved = { ...shiftedHand(original, 0.3), side: original.side === "left" ? ("right" as const) : ("left" as const) };
    const a = { ...raw, hands: [moved, original] };
    const b = { ...raw, hands: [original, moved] };
    const fa = buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(a));
    expect(fa.slotHandIndices).toEqual([1, 0]); // the original (smaller wrist x) is slot A
    expect(Array.from(fa.features)).toEqual(Array.from(featuresOf(b)));
    expect(fa.features[91]).toBe(1);
  });

  it("a missing keypoint makes that hand invalid (nonFinite), not a crash", () => {
    const raw = clone(fixtures[0].raw);
    delete (raw.hands[0].keypoints as Partial<RawHand["keypoints"]>).indexTip;
    const frame = canonicalHand2DFromRawFrame(raw);
    expect(frame.hands[0]).toMatchObject({ valid: false, invalidReason: "nonFinite" });
    expect(Array.from(featuresOf(raw))).toEqual(new Array(92).fill(0));
  });

  it("no hands → empty frame → all-zero vector", () => {
    const raw = { ...clone(fixtures[0].raw), hands: [] };
    expect(canonicalHand2DFromRawFrame(raw).hands).toEqual([]);
    expect(Array.from(featuresOf(raw))).toEqual(new Array(92).fill(0));
  });
});

describe("non-finite landmarks (regression: tracker placeholder 0 must not become a valid point)", () => {
  const IMAGE = { width: 1280, height: 720 };
  const viaRuntime = (mp: ReturnType<typeof syntheticHand>) =>
    adaptMediaPipeResults({ timestamp: 0, frameIndex: 0, sessionId: "s" }, IMAGE, null, handResult(mp), new HandSideTracker());

  for (const [what, bad] of [["NaN", { x: Number.NaN, y: 0.45 }], ["+Infinity", { x: 0.6, y: Number.POSITIVE_INFINITY }]] as const) {
    it(`a ${what} image landmark (indexTip) is rejected by Runtime → CanonicalHand2D`, () => {
      const mp = syntheticHand({ x: 0.55, y: 0.6 }, "Right");
      mp.image[CANONICAL_HAND_JOINTS.indexOf("indexTip")] = { ...bad, z: 0, visibility: 0 };

      // Runtime: the tracking layer keeps a finite placeholder (its invariant) but flags it …
      const raw = viaRuntime(mp);
      const kp = raw.hands[0].keypoints.indexTip;
      expect(Number.isFinite(kp.image.x) && Number.isFinite(kp.image.y)).toBe(true);
      expect(kp.imageFinite).toBe(false);
      // … and the 2D adapter restores NaN, so the SHARED validity rule rejects the hand.
      const runtimeFrame = canonicalHand2DFromRawFrame(raw);
      expect(runtimeFrame.hands[0]).toMatchObject({ valid: false, invalidReason: "nonFinite" });
      expect(Array.from(buildHandGestureStaticFeatures(runtimeFrame).features)).toEqual(new Array(92).fill(0));
      // the shared rule itself, on the identical 21 points, says nonFinite
      expect(canonicalHand2D(mp.image.map((p) => ({ x: p.x, y: p.y }))).invalidReason).toBe("nonFinite");
    });
  }

  it("the explicit flag is what closes the gap: without it the placeholder would pass as a valid point", () => {
    const mp = syntheticHand({ x: 0.55, y: 0.6 }, "Right");
    mp.image[CANONICAL_HAND_JOINTS.indexOf("indexTip")] = { x: Number.NaN, y: 0.45, z: 0, visibility: 0 };
    const raw = viaRuntime(mp);
    const stripped = clone(raw);
    for (const k of Object.values(stripped.hands[0].keypoints)) delete k.imageFinite;
    expect(canonicalHand2DFromRawFrame(stripped).hands[0].valid).toBe(true); // the old, silent behavior
    expect(canonicalHand2DFromRawFrame(raw).hands[0].valid).toBe(false);
  });

  it("a world-only defect does not invalidate the 2D hand (image values were measured)", () => {
    const mp = syntheticHand({ x: 0.55, y: 0.6 }, "Right");
    mp.world[8] = { x: Number.NaN, y: 0, z: 0, visibility: 0 };
    const raw = viaRuntime(mp);
    expect(raw.hands[0].quality.finite).toBe(false); // tracker-level verdict (3D path) unchanged
    expect(canonicalHand2DFromRawFrame(raw).hands[0].valid).toBe(true);
  });
});
