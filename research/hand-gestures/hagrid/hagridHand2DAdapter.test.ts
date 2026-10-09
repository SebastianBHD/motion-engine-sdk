/**
 * HaGRIDHand2DAdapter: geometric landmark ↔ box association and the record → CanonicalHand2DFrame
 * contract, on synthetic records.
 */
import { describe, expect, it } from "vitest";
import type { Vec2 } from "@/math/types";
import { CANONICAL_HAND_JOINTS } from "@/perception/canonical/canonicalHandSpec";
import { adaptHagridSample, associateHagridLandmarks, HAGRID_HAND_LANDMARK_NAMES, hagridBoxIndicesWithLabel, parseHagridRecord } from ".";
import { buildHandGestureStaticFeatures } from "@/perception/handGestures/model/hand2DFeatures";
import { frameOf, imageHand } from "../../../tests/handGestures/hand2DBuilders";

const box = (pts: Vec2[], pad = 0.01) => {
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y);
  return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) - Math.min(...xs) + 2 * pad, Math.max(...ys) - Math.min(...ys) + 2 * pad];
};
const lm = (pts: Vec2[]) => pts.map((p) => [p.x, p.y]);
function record(hands: Vec2[][], labels: string[], landmarks?: unknown[], extra: Record<string, unknown> = {}) {
  return {
    bboxes: hands.map((h) => box(h)),
    labels,
    hand_landmarks: landmarks ?? hands.map(lm),
    united_bbox: null,
    united_label: null,
    user_id: "a".repeat(32),
    meta: { age: [30], gender: ["female"], race: [null] },
    ...extra,
  };
}

const gesture = () => imageHand({ wrist: { x: 0.3, y: 0.6 }, size: 0.05, pose: "thumbRaised" });
const relaxed = () => imageHand({ wrist: { x: 0.7, y: 0.8 }, size: 0.045, angleDeg: 170 });
const features = (r: ReturnType<typeof adaptHagridSample>) => {
  if (!r.ok) throw new Error(`rejected: ${r.reason}`);
  return Array.from(buildHandGestureStaticFeatures(r.frame).features);
};

describe("landmark naming", () => {
  it("HaGRID landmarks map to the 21-name canonical hand order by name", () => {
    expect([...HAGRID_HAND_LANDMARK_NAMES]).toEqual([...CANONICAL_HAND_JOINTS]);
  });
});

describe("HaGRID record parsing", () => {
  it("rejects malformed records instead of guessing", () => {
    expect(parseHagridRecord(null)).toEqual({ ok: false, reason: "notAnObject" });
    expect(parseHagridRecord({ bboxes: [] })).toEqual({ ok: false, reason: "missingArrays" });
    expect(parseHagridRecord({ bboxes: [[0, 0, 1, 1]], labels: [], hand_landmarks: [[]] })).toEqual({ ok: false, reason: "lengthMismatch" });
  });

  it("classifies landmark entries", () => {
    const g = lm(gesture());
    const statuses = parseHagridRecord({
      bboxes: [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1]],
      labels: ["a", "a", "a", "a", "a", "a"],
      hand_landmarks: [g, [], g.slice(1), g.map((p) => [...p, 0]), g.map((p, i) => (i ? p : ["x", 1])), "nope"],
    });
    expect(statuses.ok && statuses.record.landmarkSets.map((s) => s.status)).toEqual(["ok", "empty", "wrongCount", "wrongDims", "nonNumeric", "notList"]);
  });
});

describe("B. geometric association", () => {
  it("index-aligned single-hand record: the gesture box gets its own set, the secondary box its own", () => {
    const rec = record([gesture(), relaxed()], ["like", "no_gesture"]);
    const r = adaptHagridSample({ imageId: "img", record: rec, boxIndices: hagridBoxIndicesWithLabel(rec, "like") });
    expect(r.ok && r.landmarkSetIndices).toEqual([0]);
    expect(r.associations.map((a) => [a.kind, a.boxIndex])).toEqual([["own", 0], ["own", 1]]);
    expect(features(r)).toEqual(Array.from(buildHandGestureStaticFeatures(frameOf(gesture())).features));
    expect(r.ok && r.frame.sampleId).toBe("img");
  });

  it("swapped landmark order is re-associated geometrically: the gesture box never takes the secondary hand", () => {
    const aligned = record([gesture(), relaxed()], ["like", "no_gesture"]);
    const swapped = record([gesture(), relaxed()], ["like", "no_gesture"], [lm(relaxed()), lm(gesture())]);
    const r = adaptHagridSample({ imageId: "img", record: swapped, boxIndices: [0] });
    expect(r.ok && r.landmarkSetIndices).toEqual([1]);
    expect(r.associations.map((a) => a.kind)).toEqual(["other", "other"]);
    expect(features(r)).toEqual(features(adaptHagridSample({ imageId: "img", record: aligned, boxIndices: [0] })));
    // the secondary no_gesture box, requested on its own, gets the relaxed hand
    const ng = adaptHagridSample({ imageId: "img", record: swapped, boxIndices: [1] });
    expect(features(ng)).toEqual(Array.from(buildHandGestureStaticFeatures(frameOf(relaxed())).features));
  });

  it("a set contained by two overlapping boxes with no clear winner is ambiguous and rejected", () => {
    const h = gesture();
    const rec = { ...record([h, h], ["like", "like"], [lm(h), []]) };
    const r = adaptHagridSample({ imageId: "img", record: rec, boxIndices: [0] });
    expect(r.associations[0].kind).toBe("ambiguous");
    expect(r).toMatchObject({ ok: false, reason: "ambiguousLandmarkSet", boxIndex: 0 });
  });

  it("two sets claiming the same box are both ambiguous; the other box has none", () => {
    const g = gesture();
    const nearby = g.map((p) => ({ x: p.x + 0.004, y: p.y + 0.002 }));
    const rec = record([relaxed(), g], ["no_gesture", "like"], [lm(g), lm(nearby)]);
    const assoc = associateHagridLandmarks((parseHagridRecord(rec) as { ok: true; record: never }).record);
    expect(assoc.map((a) => a.kind)).toEqual(["ambiguous", "ambiguous"]);
    expect(adaptHagridSample({ imageId: "i", record: rec, boxIndices: [1] })).toMatchObject({ ok: false, reason: "ambiguousLandmarkSet" });
    expect(adaptHagridSample({ imageId: "i", record: rec, boxIndices: [0] })).toMatchObject({ ok: false, reason: "noLandmarkSetForBox" });
  });

  it("landmarks outside every box are unmatched and never assigned", () => {
    const rec = record([gesture()], ["like"], [lm(imageHand({ wrist: { x: 0.85, y: 0.2 } }))]);
    const r = adaptHagridSample({ imageId: "i", record: rec, boxIndices: [0] });
    expect(r.associations[0].kind).toBe("unmatched");
    expect(r).toMatchObject({ ok: false, reason: "noLandmarkSetForBox" });
  });

  it("the same hand landmarked twice (duplicate sets) is rejected even when each set sits in its own box", () => {
    const a = imageHand({ wrist: { x: 0.5, y: 0.6 }, size: 0.05 });
    const b = a.map((p) => ({ x: p.x + 0.003, y: p.y + 0.003 }));
    const rec = record([a, b], ["timeout", "timeout"], undefined, { bboxes: [box(a, 0), box(b, 0)] });
    const r = adaptHagridSample({ imageId: "i", record: rec, boxIndices: [0, 1] });
    expect(r.associations.map((x) => [x.kind, x.duplicate])).toEqual([["own", true], ["own", true]]);
    expect(r).toMatchObject({ ok: false, reason: "duplicateLandmarkSet" });
  });
});

describe("two-hand samples", () => {
  const left = () => imageHand({ wrist: { x: 0.35, y: 0.6 }, size: 0.05, angleDeg: 40, flipX: true });
  const right = () => imageHand({ wrist: { x: 0.55, y: 0.6 }, size: 0.05, angleDeg: -40 });

  it("two distinct associated hands → two hands; slot order from wrist x, independent of box order", () => {
    const rec = record([right(), left()], ["hand_heart", "hand_heart"]);
    const r01 = adaptHagridSample({ imageId: "i", record: rec, boxIndices: [0, 1] });
    const r10 = adaptHagridSample({ imageId: "i", record: rec, boxIndices: [1, 0] });
    expect(r01.ok && r01.frame.hands).toHaveLength(2);
    expect(features(r01)).toEqual(features(r10));
    expect(features(r01)).toEqual(Array.from(buildHandGestureStaticFeatures(frameOf(left(), right())).features));
    expect(features(r01)[91]).toBe(1);
  });

  it("only one usable hand → the two-hand sample is rejected, never downgraded to one hand", () => {
    const rec = record([right(), left()], ["timeout", "timeout"], [lm(right()), []]);
    expect(adaptHagridSample({ imageId: "i", record: rec, boxIndices: [0, 1] })).toMatchObject({ ok: false, reason: "noLandmarkSetForBox", boxIndex: 1 });
  });

  it("invalid box selections are rejected", () => {
    const rec = record([right(), left()], ["x", "x"]);
    for (const boxIndices of [[], [0, 0], [2], [-1], [0.5], [0, 1, 1]]) {
      expect(adaptHagridSample({ imageId: "i", record: rec, boxIndices })).toMatchObject({ ok: false, reason: "invalidBoxSelection" });
    }
  });
});

describe("I. invalid inputs through the adapter", () => {
  it("malformed record / malformed box / degenerate geometry are rejected with a reason", () => {
    expect(adaptHagridSample({ imageId: "i", record: "nope", boxIndices: [0] })).toMatchObject({ ok: false, reason: "malformedRecord" });
    const rec = record([gesture()], ["like"], undefined, { bboxes: [[0.1, 0.1, 0, 0.2]] });
    expect(adaptHagridSample({ imageId: "i", record: rec, boxIndices: [0] })).toMatchObject({ ok: false, reason: "malformedBox" });
    const inside = gesture()[9]; // a point inside the box: the set associates, then fails the shared validity rule
    const collapsed = gesture().map(() => ({ ...inside }));
    const degenerate = record([gesture()], ["like"], [lm(collapsed)]);
    expect(adaptHagridSample({ imageId: "i", record: degenerate, boxIndices: [0] })).toMatchObject({ ok: false, reason: "invalidHandGeometry" });
  });

  it("coordinates slightly outside [0, 1] are accepted and copied unclamped", () => {
    const edge = imageHand({ wrist: { x: 0.97, y: 1.03 }, size: 0.05, angleDeg: 120 });
    const r = adaptHagridSample({ imageId: "i", record: record([edge], ["call"]), boxIndices: [0] });
    expect(r.ok && r.frame.hands[0].joints).toEqual(edge);
    expect(edge.some((p) => p.x > 1 || p.y > 1)).toBe(true);
  });
});
