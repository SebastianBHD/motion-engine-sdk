/**
 * Training ↔ runtime parity of the Hand Gestures V1 input: the same 21 image points delivered as a live
 * RawTrackingFrame or as a HaGRID annotation record must produce a bit-identical R1 feature vector, and
 * non-finite landmarks must be rejected by both paths.
 */
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Vec2 } from "@/math/types";
import { canonicalHand2DFromRawFrame } from "@/perception/adapters/runtimeHand2DAdapter";
import { CANONICAL_HAND_JOINTS } from "@/perception/canonical/canonicalHandSpec";
import { buildHandGestureStaticFeatures } from "@/perception/handGestures/model/hand2DFeatures";
import { HandSideTracker } from "@/tracking/HandSideTracker";
import { adaptMediaPipeResults } from "@/tracking/mediapipe/MediaPipeAdapter";
import type { RawHand, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { handResult, syntheticHand } from "../../../tests/fixtures/mediapipe";
import { adaptHagridSample, HAGRID_HAND_LANDMARK_NAMES } from ".";

const DIR = path.join(__dirname, "../../..", "tests/fixtures/tracker-frames");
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

describe("non-finite landmark parity (regression: tracker placeholder 0 must not become a valid point)", () => {
  // Same 21 MediaPipe image landmarks fed to BOTH paths: the live MediaPipe adapter and a HaGRID record.
  const IMAGE = { width: 1280, height: 720 };
  const viaRuntime = (mp: ReturnType<typeof syntheticHand>) =>
    adaptMediaPipeResults({ timestamp: 0, frameIndex: 0, sessionId: "s" }, IMAGE, null, handResult(mp), new HandSideTracker());
  const hagridRecordFrom = (pts: { x: number; y: number }[]) => {
    const finite = pts.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    const xs = finite.map((p) => p.x);
    const ys = finite.map((p) => p.y);
    return {
      bboxes: [[Math.min(...xs) - 0.01, Math.min(...ys) - 0.01, Math.max(...xs) - Math.min(...xs) + 0.02, Math.max(...ys) - Math.min(...ys) + 0.02]],
      labels: ["any"],
      hand_landmarks: [pts.map((p) => [p.x, p.y])],
      united_bbox: null,
      united_label: null,
      user_id: "0".repeat(32),
      meta: {},
    };
  };

  it("control: a clean hand is accepted by both paths with a bit-identical F", () => {
    const mp = syntheticHand({ x: 0.55, y: 0.6 }, "Right");
    const runtime = buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(viaRuntime(mp))).features;
    const r = adaptHagridSample({ imageId: "x", record: hagridRecordFrom(mp.image), boxIndices: [0] });
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    expect(runtime[42]).toBe(1);
    expect(Buffer.from(buildHandGestureStaticFeatures(r.frame).features.buffer)).toEqual(Buffer.from(runtime.buffer));
  });

  for (const [what, bad] of [["NaN", { x: Number.NaN, y: 0.45 }], ["+Infinity", { x: 0.6, y: Number.POSITIVE_INFINITY }]] as const) {
    it(`a ${what} image landmark (indexTip) is rejected by HaGRID → CanonicalHand2D as well as by the runtime`, () => {
      const mp = syntheticHand({ x: 0.55, y: 0.6 }, "Right");
      mp.image[CANONICAL_HAND_JOINTS.indexOf("indexTip")] = { ...bad, z: 0, visibility: 0 };
      expect(canonicalHand2DFromRawFrame(viaRuntime(mp)).hands[0]).toMatchObject({ valid: false, invalidReason: "nonFinite" });
      // Dataset: the same points as a HaGRID annotation are never turned into a hand.
      const pts = mp.image.map((p) => ({ x: p.x, y: p.y }));
      const r = adaptHagridSample({ imageId: "x", record: hagridRecordFrom(pts), boxIndices: [0] });
      expect(r).toMatchObject({ ok: false, reason: "noLandmarkSetForBox" });
      expect(r.associations[0].kind).toBe("noLandmarks");
    });
  }
});

/** The HaGRID annotation a hand with these runtime image points would have (MediaPipe topology, normalized). */
function asHagridRecord(hands: RawHand[]) {
  const pts = (h: RawHand): Vec2[] => HAGRID_HAND_LANDMARK_NAMES.map((n) => h.keypoints[n].image);
  const bbox = (p: Vec2[]) => {
    const xs = p.map((q) => q.x);
    const ys = p.map((q) => q.y);
    return [Math.min(...xs) - 0.01, Math.min(...ys) - 0.01, Math.max(...xs) - Math.min(...xs) + 0.02, Math.max(...ys) - Math.min(...ys) + 0.02];
  };
  return {
    bboxes: hands.map((h) => bbox(pts(h))),
    labels: hands.map(() => "any"),
    hand_landmarks: hands.map((h) => pts(h).map((p) => [p.x, p.y])),
    united_bbox: null,
    united_label: null,
    user_id: "0".repeat(32),
    meta: { age: [null], gender: [null], race: [null] },
  };
}

describe("cross-source parity: RawTrackingFrame vs HaGRID record → identical F", () => {
  for (const { name, raw } of fixtures) {
    it(`${name}: one hand`, () => {
      const r = adaptHagridSample({ imageId: "x", record: asHagridRecord(raw.hands), boxIndices: [0] });
      expect(r.ok).toBe(true);
      if (!r.ok) return;
      const fromDataset = buildHandGestureStaticFeatures(r.frame).features;
      expect(Buffer.from(fromDataset.buffer)).toEqual(Buffer.from(featuresOf(raw).buffer));
    });
  }

  it("two hands (box order reversed in the record)", () => {
    const raw = clone(fixtures[1].raw);
    const second = shiftedHand(fixtures[2].raw.hands[0], 0.35);
    const runtime = { ...raw, hands: [raw.hands[0], second] };
    const r = adaptHagridSample({ imageId: "x", record: asHagridRecord([second, raw.hands[0]]), boxIndices: [0, 1] });
    expect(r.ok).toBe(true);
    if (!r.ok) return;
    const fromDataset = buildHandGestureStaticFeatures(r.frame).features;
    expect(fromDataset[91]).toBe(1);
    expect(Buffer.from(fromDataset.buffer)).toEqual(Buffer.from(featuresOf(runtime).buffer));
  });
});
