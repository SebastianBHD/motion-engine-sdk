/**
 * Phase 1.25 hardening: (1) hallucinated bodies must not drive hand sides;
 * (2) two real hands touching must survive while detector duplicates are still
 * removed; (3) tracks stay stable through approach → contact → separation.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { bodyWithWrists, candidate, IMAGE, setBodyHand } from "../fixtures/hands";
import { compareDetections, dropDuplicateHands, type HandCandidate } from "@/tracking/handAssignment";
import { assessBodyPlausibility, HandSideTracker } from "@/tracking/HandSideTracker";
import { BODY_PLAUSIBILITY } from "@/tracking/trackingThresholds";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";

const DT = 33;
const loadReal = (name: string): RawTrackingFrame =>
  JSON.parse(readFileSync(path.join(__dirname, "../fixtures/tracker-frames", `hand-only-${name}.raw.json`), "utf8"));
const toCandidate = (h: RawTrackingFrame["hands"][number]): HandCandidate => {
  const { keypoints, score, detection, quality } = h;
  return { keypoints, score, detection, quality };
};

// ---------------------------------------------------------------------------
describe("body plausibility gate — REAL hand-only captures (pose hallucinated inside the hand)", () => {
  for (const [name, reason] of [
    ["thumb_up", "shouldersInsideHand"],
    ["pointing_up", "bodyTooSmall"],
    ["victory", "bodyTooSmall"],
  ] as const) {
    it(`${name}: the high-visibility hallucinated body is rejected (${reason})`, () => {
      const raw = loadReal(name);
      // The hallucinated shoulders really do have high visibility — the gate must not rely on it.
      expect(raw.body!.keypoints.leftShoulder.confidence).toBeGreaterThan(0.9);
      const gate = assessBodyPlausibility(raw.body, raw.hands.map(toCandidate), raw.image);
      expect(gate).toMatchObject({ plausible: false, reason });
    });
  }

  it("thumb_up: the confident classifier (left 0.99) decides, frame after frame (was RIGHT in v3)", () => {
    const raw = loadReal("thumb_up");
    const c = toCandidate(raw.hands[0]);
    expect(c.detection).toMatchObject({ classifierSide: "left" });
    expect(c.detection.classifierScore!).toBeGreaterThan(0.98);
    const t = new HandSideTracker();
    for (let i = 0; i < 30; i++) {
      const out = t.assign([c], raw.body, i * DT, raw.image);
      expect(out[0].side).toBe("left");
      expect(t.lastDiagnostics.body.plausible).toBe(false);
    }
  });
});

describe("body plausibility gate — normal bodies are still trusted", () => {
  it("full body + LEFT hand at the left wrist", () => {
    const body = bodyWithWrists({ x: 0.7, y: 0.6 }, { x: 0.3, y: 0.6 });
    const t = new HandSideTracker();
    const out = t.assign([candidate({ x: 0.7, y: 0.6 }, "right", 0.7)], body, 0, IMAGE);
    expect(t.lastDiagnostics.body).toMatchObject({ plausible: true, reason: "ok" });
    expect(out[0]).toMatchObject({ side: "left", track: { sideMethod: "body" } });
  });

  it("full body + RIGHT hand at the right wrist", () => {
    const body = bodyWithWrists({ x: 0.7, y: 0.6 }, { x: 0.3, y: 0.6 });
    const out = new HandSideTracker().assign([candidate({ x: 0.3, y: 0.6 }, "left", 0.7)], body, 0, IMAGE);
    expect(out[0]).toMatchObject({ side: "right", track: { sideMethod: "body" } });
  });

  it("only one arm visible: still trusted (shoulders are what the gate checks)", () => {
    const body = bodyWithWrists({ x: 0.62, y: 0.3 }, { x: 0.35, y: 0.95 }, 0.98);
    const r = { x: 0.35, y: 0.95 };
    setBodyHand(body, "right", { wrist: r, index: r, pinky: r, thumb: r }, 0.2);
    const t = new HandSideTracker();
    const out = t.assign([candidate({ x: 0.61, y: 0.31 }, "right", 0.9)], body, 0, IMAGE);
    expect(t.lastDiagnostics.body.plausible).toBe(true);
    expect(out[0].side).toBe("left");
  });

  it("hand close to the camera with a close (wide-shouldered) body is trusted", () => {
    const body = bodyWithWrists({ x: 0.75, y: 0.55 }, { x: 0.28, y: 0.97 });
    body.keypoints.leftShoulder.image = { x: 0.95, y: 0.9 };
    body.keypoints.rightShoulder.image = { x: 0.1, y: 0.92 }; // ~1.5 image heights apart
    const hand = candidate({ x: 0.9, y: 0.75 }, "right", 0.95, { scale: 3, fingersUp: true });
    const gate = assessBodyPlausibility(body, [hand], IMAGE);
    expect(gate.plausible).toBe(true);
  });

  it("a normal-distance body with a hand pushed at the lens is ignored (hand ≫ shoulders)", () => {
    const body = bodyWithWrists({ x: 0.7, y: 0.6 }, { x: 0.3, y: 0.6 }); // shoulder width ≈ 0.43
    const hugeHand = candidate({ x: 0.5, y: 0.95 }, "left", 0.9, { scale: 5, fingersUp: true });
    expect(hugeHand.quality.imageSize).toBeGreaterThan(BODY_PLAUSIBILITY.MAX_HAND_TO_SHOULDER_RATIO * 0.43);
    expect(assessBodyPlausibility(body, [hugeHand], IMAGE)).toMatchObject({ plausible: false, reason: "handTooLargeForBody" });
  });

  it("no body / shoulders not visible", () => {
    expect(assessBodyPlausibility(null, [], IMAGE).reason).toBe("noBody");
    const body = bodyWithWrists({ x: 0.7, y: 0.6 }, { x: 0.3, y: 0.6 });
    body.keypoints.leftShoulder.confidence = 0.2;
    expect(assessBodyPlausibility(body, [], IMAGE).reason).toBe("shouldersNotVisible");
  });
});

// ---------------------------------------------------------------------------
describe("duplicates vs two real hands touching", () => {
  // A LEFT hand is the mirror image of the default (right) hand shape.
  const leftHand = (x: number, y = 0.5) => candidate({ x, y }, "left", 0.9, { mirror: true, fingersUp: true });
  const rightHand = (x: number, y = 0.5) => candidate({ x, y }, "right", 0.9, { fingersUp: true });

  it("two separated hands: kept, not even overlapping", () => {
    const r = dropDuplicateHands([leftHand(0.7), rightHand(0.3)], IMAGE);
    expect(r).toMatchObject({ duplicatesRemoved: 0, overlappingKept: 0 });
    expect(r.kept).toHaveLength(2);
  });

  it("palms pressed together: image AND 3D nearly identical (flat palms ≈ mirror-symmetric), opposite confident labels → both survive", () => {
    const a = leftHand(0.5);
    const b = rightHand(0.5);
    const cmp = compareDetections(a, b, IMAGE);
    expect(cmp.imageIdentical).toBe(true);
    const r = dropDuplicateHands([a, b], IMAGE);
    expect(r.kept).toHaveLength(2);
    expect(r).toMatchObject({ duplicatesRemoved: 0, overlappingKept: 1 });
  });

  it("palms together with UNINFORMATIVE labels survive when two tracks were just there", () => {
    const a = candidate({ x: 0.5, y: 0.5 }, "left", 0.55, { mirror: true, fingersUp: true });
    const b = candidate({ x: 0.5, y: 0.5 }, "left", 0.6, { fingersUp: true });
    expect(dropDuplicateHands([a, b], IMAGE).kept).toHaveLength(1); // no evidence at all → treated as duplicate
    expect(dropDuplicateHands([a, b], IMAGE, () => true).kept).toHaveLength(2); // temporal evidence keeps both
  });

  it("two overlapping hands with clearly different 3D shapes survive even without labels", () => {
    const open = candidate({ x: 0.5, y: 0.5 }, null, 0, { fingersUp: true });
    const bent = candidate({ x: 0.5, y: 0.5 }, null, 0, { fingersUp: true, scale: 1 });
    // Curl the second hand's fingers in 3D (image stays overlapping).
    for (const n of ["indexTip", "middleTip", "ringTip", "pinkyTip", "indexDip", "middleDip", "ringDip", "pinkyDip"] as const) {
      bent.keypoints[n].world = { ...bent.keypoints[n].world, z: bent.keypoints[n].world.z + 0.06 };
    }
    const cmp = compareDetections(open, bent, IMAGE);
    expect(cmp.imageIdentical).toBe(true);
    expect(cmp.duplicate).toBe(false);
    expect(dropDuplicateHands([open, bent], IMAGE).kept).toHaveLength(2);
  });

  it("wrists nearly coincident, different hands (old wrist+MCP rule dropped these): both survive", () => {
    const r = dropDuplicateHands([leftHand(0.5, 0.5), rightHand(0.505, 0.5)], IMAGE);
    expect(r.kept).toHaveLength(2);
  });

  it("near-identical detector duplicate (same image layout AND same 3D shape): removed", () => {
    const r = dropDuplicateHands([rightHand(0.5), rightHand(0.503, 0.501)], IMAGE);
    expect(r).toMatchObject({ duplicatesRemoved: 1 });
    expect(r.kept).toHaveLength(1);
  });

  it("one hand duplicated by the detector with low-confidence DIFFERENT labels (classifier noise): still removed", () => {
    const a = candidate({ x: 0.5, y: 0.5 }, "left", 0.6, { fingersUp: true });
    const b = candidate({ x: 0.502, y: 0.5 }, "right", 0.65, { fingersUp: true });
    expect(dropDuplicateHands([a, b], IMAGE).kept).toHaveLength(1);
  });

  it("a duplicate is kept when two hands of different sides were just tracked at that spot", () => {
    const r = dropDuplicateHands([rightHand(0.5), rightHand(0.502)], IMAGE, () => true);
    expect(r.kept).toHaveLength(2);
  });
});

describe("tracks through approach → contact → separation (clap / palms together)", () => {
  it("both hands stay alive with stable track ids and sides", () => {
    const t = new HandSideTracker();
    const xs: Array<[number, number]> = [];
    for (let i = 0; i <= 8; i++) xs.push([0.75 - (0.25 * i) / 8, 0.25 + (0.25 * i) / 8]); // approach
    for (let i = 0; i < 4; i++) xs.push([0.5, 0.5]); // contact (fully overlapping in the image)
    for (let i = 1; i <= 8; i++) xs.push([0.5 + (0.25 * i) / 8, 0.5 - (0.25 * i) / 8]); // separation
    let ids: { left: number; right: number } | null = null;
    xs.forEach(([lx, rx], i) => {
      const body = bodyWithWrists({ x: lx, y: 0.5 }, { x: rx, y: 0.5 });
      const out = t.assign(
        [candidate({ x: lx, y: 0.5 }, "left", 0.8, { mirror: true, fingersUp: true }), candidate({ x: rx, y: 0.5 }, "right", 0.8, { fingersUp: true })],
        body,
        i * DT,
        IMAGE,
      );
      expect(out, `frame ${i}`).toHaveLength(2);
      expect(t.lastDiagnostics.duplicatesRemoved).toBe(0);
      const left = out.find((h) => h.side === "left")!;
      const right = out.find((h) => h.side === "right")!;
      ids ??= { left: left.track.trackId, right: right.track.trackId };
      expect(left.track.trackId, `left id at frame ${i}`).toBe(ids.left);
      expect(right.track.trackId, `right id at frame ${i}`).toBe(ids.right);
    });
    expect(t.lastDiagnostics.overlappingKept).toBe(0); // separated again at the end
  });

  it("crossed hands (each passes over the other's side) keep their sides", () => {
    const t = new HandSideTracker();
    for (let i = 0; i <= 12; i++) {
      const u = i / 12;
      const lx = 0.7 - 0.4 * u;
      const rx = 0.3 + 0.4 * u;
      const body = bodyWithWrists({ x: lx, y: 0.5 }, { x: rx, y: 0.55 });
      const out = t.assign(
        [candidate({ x: lx, y: 0.5 }, "right", 0.6, { mirror: true }), candidate({ x: rx, y: 0.55 }, "right", 0.6)],
        body,
        i * DT,
        IMAGE,
      );
      expect(out).toHaveLength(2);
      expect(out.find((h) => h.side === "left")!.keypoints.wrist.image.x).toBeCloseTo(lx);
    }
  });
});
