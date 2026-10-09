import { describe, expect, it } from "vitest";
import { HandSideTracker } from "@/tracking/HandSideTracker";
import { HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import { adaptMediaPipeResults, anatomicalSideFromLabel, type MPHandResult, type MPPoseResult } from "@/tracking/mediapipe/MediaPipeAdapter";
import { MP_HAND_INDEX } from "@/tracking/mediapipe/landmarkMapping";
import { handResult, syntheticHand, syntheticPose } from "../fixtures/mediapipe";

const IMAGE = { width: 1280, height: 720 };
const ctx = (timestamp = 0, frameIndex = 0) => ({ timestamp, frameIndex, sessionId: "s1" });
const adapt = (pose: MPPoseResult | null, hands: MPHandResult | null, tracker = new HandSideTracker(), t = 0) =>
  adaptMediaPipeResults(ctx(t), IMAGE, pose, hands, tracker);

describe("MediaPipe → RawTrackingFrame", () => {
  it("maps landmarks to named anatomical keypoints", () => {
    const k = adapt(syntheticPose(), null).body!.keypoints;
    // Subject's left appears on the image right in an unmirrored frame…
    expect(k.leftShoulder.image.x).toBeGreaterThan(k.rightShoulder.image.x);
    // …and is canonical +X.
    expect(k.leftShoulder.world.x).toBeGreaterThan(0);
    expect(k.rightShoulder.world.x).toBeLessThan(0);
  });

  it("converts camera axes to canonical: up is +Y, toward camera is +Z", () => {
    const k = adapt(syntheticPose(), null).body!.keypoints;
    expect(k.leftShoulder.world.y).toBeGreaterThan(k.leftHip.world.y); // shoulders above hips
    expect(k.leftAnkle.world.y).toBeLessThan(k.leftHip.world.y);
    // Wrists are 5 cm closer to the camera than the hips (MediaPipe z = −0.05).
    expect(k.leftWrist.world.z).toBeCloseTo(0.05);
  });

  it("preserves chirality (no reflection): left→up→forward is right-handed", () => {
    const k = adapt(syntheticPose(), null).body!.keypoints;
    const left = { x: k.leftShoulder.world.x - k.rightShoulder.world.x, y: 0, z: 0 };
    const up = { x: 0, y: k.leftShoulder.world.y - k.leftHip.world.y, z: 0 };
    // (left × up).z > 0 → forward = +Z, toward the camera, as the person faces it.
    expect(left.x * up.y - left.y * up.x).toBeGreaterThan(0);
  });

  it("carries the step identity (timestamp, frameIndex, sessionId)", () => {
    const f = adaptMediaPipeResults({ timestamp: 123.4, frameIndex: 7, sessionId: "abc" }, IMAGE, null, null, new HandSideTracker());
    expect([f.timestamp, f.frameIndex, f.sessionId]).toEqual([123.4, 7, "abc"]);
  });

  it("swaps MediaPipe handedness labels because we feed unmirrored frames", () => {
    expect(anatomicalSideFromLabel("Left")).toBe("right");
    expect(anatomicalSideFromLabel("Right")).toBe("left");
    expect(anatomicalSideFromLabel("unknown")).toBeNull();
  });

  it("assigns hand sides by proximity to the body wrists, overriding the label", () => {
    // Hand at the subject's LEFT wrist (image x 0.65), but labelled as if it were the right.
    const frame = adapt(syntheticPose(), handResult(syntheticHand({ x: 0.65, y: 0.58 }, "Left")));
    expect(frame.hands).toHaveLength(1);
    expect(frame.hands[0].side).toBe("left");
    expect(frame.hands[0].track.sideMethod).toBe("body");
  });

  it("falls back to the (swapped) label when there is no body", () => {
    const frame = adapt(null, handResult(syntheticHand({ x: 0.3, y: 0.5 }, "Right")));
    expect(frame.hands[0].side).toBe("left");
    expect(frame.hands[0].track.sideMethod).toBe("classifier");
  });

  it("never assigns two hands to the same side", () => {
    const hands = handResult(syntheticHand({ x: 0.64, y: 0.58 }, "Left"), syntheticHand({ x: 0.36, y: 0.58 }, "Left"));
    const frame = adapt(syntheticPose(), hands);
    expect(frame.hands.map((h) => h.side).sort()).toEqual(["left", "right"]);
    expect(frame.hands.find((h) => h.side === "left")!.keypoints.wrist.image.x).toBeCloseTo(0.64);
  });

  it("drops a duplicate detection of the same physical hand (identical layout + 3D shape, noisy labels)", () => {
    const hands = handResult(syntheticHand({ x: 0.5, y: 0.4 }, "Left", 0.9), syntheticHand({ x: 0.51, y: 0.405 }, "Right", 0.6));
    const frame = adapt(null, hands);
    expect(frame.hands).toHaveLength(1);
    expect(frame.hands[0].side).toBe("right"); // provider-order first ("Left" label, swapped)
    expect(frame.handAssignment).toMatchObject({ detections: 2, duplicatesRemoved: 1 });
  });

  it("keeps both when the provider confidently labels them as opposite hands (palms together)", () => {
    const hands = handResult(syntheticHand({ x: 0.5, y: 0.4 }, "Left", 0.9), syntheticHand({ x: 0.505, y: 0.402 }, "Right", 0.92));
    const frame = adapt(null, hands);
    expect(frame.hands.map((h) => h.side).sort()).toEqual(["left", "right"]);
    expect(frame.handAssignment).toMatchObject({ detections: 2, duplicatesRemoved: 0, overlappingKept: 1 });
  });

  it("preserves the measured handedness label + score (converted to anatomical) and all 21 landmarks", () => {
    const h = syntheticHand({ x: 0.6, y: 0.5 }, "Left", 0.87);
    const hand = adapt(null, handResult(h)).hands[0];
    expect(hand.detection).toEqual({ classifierSide: "right", classifierScore: 0.87, landmarkConfidenceAvailable: false });
    expect(Object.keys(hand.keypoints)).toEqual([...HAND_KEYPOINT_NAMES]);
    for (const name of HAND_KEYPOINT_NAMES) {
      const src = h.world[MP_HAND_INDEX[name]];
      expect(hand.keypoints[name].world).toEqual({ x: src.x, y: src.y === 0 ? 0 : -src.y, z: src.z === 0 ? 0 : -src.z });
      expect(hand.keypoints[name].image.x).toBe(h.image[MP_HAND_INDEX[name]].x);
    }
  });

  it("does not invent per-landmark hand confidence (flagged as unavailable)", () => {
    const hand = adapt(null, handResult(syntheticHand({ x: 0.6, y: 0.5 }, "Left"))).hands[0];
    expect(hand.detection.landmarkConfidenceAvailable).toBe(false);
    // The legacy per-keypoint value is the uniform "belongs to a detected hand" marker, not a measurement.
    expect(new Set(Object.values(hand.keypoints).map((k) => k.confidence))).toEqual(new Set([1]));
  });

  it("attaches deterministic quality metadata to each hand", () => {
    const hand = adapt(null, handResult(syntheticHand({ x: 0.6, y: 0.5 }, "Left"))).hands[0];
    expect(hand.quality.finite).toBe(true);
    expect(hand.quality.geometryOk).toBe(true);
    expect(hand.quality.valid).toBe(true);
  });

  it("produces JSON-serializable output with no MediaPipe objects", () => {
    const frame = adapt(syntheticPose(), handResult(syntheticHand({ x: 0.6, y: 0.5 }, "Left")));
    expect(JSON.parse(JSON.stringify(frame))).toEqual(frame);
  });

  it("rejects truncated results and non-finite values safely", () => {
    const pose = syntheticPose();
    pose.worldLandmarks[0][11] = { x: NaN, y: Infinity, z: 0 };
    const w = adapt(pose, null).body!.keypoints.leftShoulder.world;
    expect([w.x, w.y, w.z].every(Number.isFinite)).toBe(true);
    expect(adapt({ landmarks: [[]], worldLandmarks: [[]] }, null).body).toBeNull();
  });

  it("records a non-finite IMAGE landmark explicitly (imageFinite: false) while keeping coordinates finite", () => {
    const h = syntheticHand({ x: 0.6, y: 0.5 }, "Left");
    h.image[8] = { x: NaN, y: 0.4, z: 0 };
    h.image[12] = { x: 0.6, y: Infinity, z: 0 };
    const hand = adapt(null, handResult(h)).hands[0];
    expect(hand.keypoints.indexTip.imageFinite).toBe(false);
    expect(hand.keypoints.middleTip.imageFinite).toBe(false);
    expect(Object.values(hand.keypoints).filter((k) => k.imageFinite === false)).toHaveLength(2);
    expect(Object.values(hand.keypoints).every((k) => Number.isFinite(k.image.x) && Number.isFinite(k.image.y))).toBe(true);
    expect(hand.quality.finite).toBe(false); // existing tracker-level verdict unchanged
    // world-only defect: image values were measured, so imageFinite stays true
    const w = syntheticHand({ x: 0.6, y: 0.5 }, "Left");
    w.world[8] = { x: NaN, y: 0, z: 0 };
    expect(Object.values(adapt(null, handResult(w)).hands[0].keypoints).every((k) => k.imageFinite === true)).toBe(true);
  });

  it("marks a hand with non-finite source landmarks as unusable (values are sanitized, never NaN)", () => {
    const h = syntheticHand({ x: 0.6, y: 0.5 }, "Left");
    h.world[8] = { x: NaN, y: 0, z: 0 };
    const hand = adapt(null, handResult(h)).hands[0];
    expect(hand.quality.finite).toBe(false);
    expect(hand.quality.valid).toBe(false);
    expect(Number.isFinite(hand.keypoints.indexTip.world.x)).toBe(true);
  });
});

describe("user-reported: single raised LEFT hand, right arm lowered (full adapter path)", () => {
  // Image-space layout of the reported frame (unmirrored): left wrist raised near
  // the face on the image RIGHT (visibility 0.99); right wrist low (visibility 0.39).
  const pose = () => {
    const p = syntheticPose();
    const set = (i: number, x: number, y: number, v: number) => {
      p.landmarks[0][i] = { x, y, z: 0, visibility: v };
      p.worldLandmarks[0][i] = { ...p.worldLandmarks[0][i], visibility: v };
    };
    set(15, 0.58, 0.32, 0.99); // left wrist
    set(16, 0.36, 0.9, 0.39); // right wrist
    return p;
  };

  for (const label of ["Left", "Right"] as const) {
    it(`assigns LEFT for 10 consecutive frames even when MediaPipe labels it "${label}"`, () => {
      const tracker = new HandSideTracker();
      for (let i = 0; i < 10; i++) {
        const f = adaptMediaPipeResults(ctx(i * 33, i), IMAGE, pose(), handResult(syntheticHand({ x: 0.585, y: 0.33 }, label, 0.97)), tracker);
        expect(f.hands).toHaveLength(1);
        expect(f.hands[0].side).toBe("left");
      }
    });
  }
});
