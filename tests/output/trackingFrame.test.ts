import { describe, expect, it } from "vitest";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { bodyFacing, imageDirection, palmFrame } from "@/output/orientation";
import { TrackingFrameBuilder } from "@/output/TrackingFrameBuilder";
import { BODY_JOINTS, HAND_JOINTS } from "@/output/types";
import { MAX_VELOCITY_GAP_MS, VelocityEstimator, IMAGE_POSITION_FILTER } from "@/output/velocity";
import { imageToViewport } from "@/output/viewport";
import { BODY_KEYPOINT_NAMES, HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { rawBody, rawFrame, rawHand } from "../fixtures/raw";

/** Runs frames through the real normalizer and the output stage, like the engine does. */
function outputs(frames: RawTrackingFrame[]) {
  const pipeline = new MotionPipeline();
  const builder = new TrackingFrameBuilder();
  return frames.map((raw) => builder.build(raw, pipeline.step(raw).observation));
}
const close = (a: { x: number; y: number; z: number } | null, b: { x: number; y: number; z: number }, eps = 1e-6) => {
  expect(a).not.toBeNull();
  expect(Math.hypot(a!.x - b.x, a!.y - b.y, a!.z - b.z)).toBeLessThan(eps);
};

describe("public vocabulary", () => {
  it("hand joints are exactly the tracker's 21 names, in order", () => {
    expect([...HAND_JOINTS]).toEqual([...HAND_KEYPOINT_NAMES]);
  });
  it("body joints = the common estimator set (+ derived neck/pelvis); no feet or body-model knuckles", () => {
    expect(BODY_JOINTS).toHaveLength(19);
    for (const j of BODY_JOINTS) if (j !== "neck" && j !== "pelvis") expect(BODY_KEYPOINT_NAMES).toContain(j);
    expect(BODY_JOINTS.some((j) => /Heel|Toe|Knuckle/.test(j))).toBe(false);
  });
});

describe("TrackingFrame", () => {
  it("carries step identity and the source image size", () => {
    const [f] = outputs([rawFrame(500, { frameIndex: 15, sessionId: "abc" })]);
    expect(f).toMatchObject({ timestamp: 500, frameIndex: 15, sessionId: "abc", image: { width: 1280, height: 720 } });
  });

  it("body: image = tracker keypoint, world = pelvis-relative meters, derived neck/pelvis, visibility threshold", () => {
    const raw = rawFrame(0);
    raw.body!.keypoints.leftKnee.confidence = 0.2;
    const [f] = outputs([raw]);
    const b = f.body!;
    expect(b.joints.leftWrist.image).toEqual(raw.body!.keypoints.leftWrist.image);
    close(b.joints.pelvis.world, { x: 0, y: 0, z: 0 });
    const ls = b.joints.leftShoulder.world!, rs = b.joints.rightShoulder.world!;
    close(b.joints.neck.world, { x: (ls.x + rs.x) / 2, y: (ls.y + rs.y) / 2, z: (ls.z + rs.z) / 2 });
    expect(b.joints.leftKnee).toMatchObject({ visible: false, confidence: 0.2 });
    expect(b.joints.leftWrist.visible).toBe(true);
    expect(f.body!.root).not.toBeNull();
  });

  it("no body → body null", () => {
    expect(outputs([rawFrame(0, { body: null })])[0].body).toBeNull();
  });

  it("left/right are the SUBJECT'S anatomical sides (taken from the tracker, never from image position)", () => {
    const left = rawHand("left");
    const [f] = outputs([rawFrame(0, { hands: [left] })]);
    expect(f.hands.left?.side).toBe("left");
    expect(f.hands.right).toBeNull();
  });

  it("hand world positions only when placed from the visible body; shape and palm are always measured", () => {
    const [withBody, noBody] = outputs([rawFrame(0, { hands: [rawHand("right")] }), rawFrame(33, { body: null, hands: [rawHand("right")], sessionId: "s2" })]);
    expect(withBody.hands.right!.worldPlacement).toBe("estimated");
    expect(withBody.hands.right!.joints.indexTip.world).not.toBeNull();
    const h = noBody.hands.right!;
    expect(h.worldPlacement).toBe("unavailable");
    expect(HAND_JOINTS.every((j) => h.joints[j].world === null)).toBe(true);
    close(h.shape!.wrist, { x: 0, y: 0, z: 0 });
    expect(h.shape!.indexTip).not.toEqual(h.shape!.wrist);
    expect(h.joints.indexTip).toMatchObject({ visible: true, confidence: 1 });
  });

  it("an invalid hand is reported but not visible", () => {
    const hand = rawHand("left");
    hand.quality = { ...hand.quality, valid: false, tooSmall: true };
    const h = outputs([rawFrame(0, { hands: [hand] })])[0].hands.left!;
    expect(h.quality).toMatchObject({ valid: false, tooSmall: true });
    expect(h.joints.indexTip).toMatchObject({ visible: false, confidence: 0, velocity: null });
  });
});

describe("orientation", () => {
  // Hands held up, fingers up, palm facing the camera. A right hand's index side is toward the subject's left (+X).
  const W = { x: 0, y: 0, z: 0 }, M = { x: 0.005, y: 0.095, z: 0 };
  it("palm normal points toward the camera (+Z) for a right AND a left hand facing it", () => {
    close(palmFrame("right", W, { x: 0.03, y: 0.09, z: 0 }, M, { x: -0.03, y: 0.08, z: 0 })!.normal, { x: 0, y: 0, z: 1 }, 1e-9);
    close(palmFrame("left", W, { x: -0.03, y: 0.09, z: 0 }, M, { x: 0.03, y: 0.08, z: 0 })!.normal, { x: 0, y: 0, z: 1 }, 1e-9);
    // the back of a right hand facing the camera → −Z
    close(palmFrame("right", W, { x: -0.03, y: 0.09, z: 0 }, M, { x: 0.03, y: 0.08, z: 0 })!.normal, { x: 0, y: 0, z: -1 }, 1e-9);
    expect(palmFrame("right", W, W, W, W)).toBeNull();
  });
  it("image direction is measured in pixel axes (not distorted by the aspect ratio)", () => {
    const d = imageDirection({ x: 0.5, y: 0.5 }, { x: 0.5 + 0.1 * (720 / 1280), y: 0.4 }, { width: 1280, height: 720 })!;
    expect(d.angle).toBeCloseTo(-Math.PI / 4, 9); // equal pixel offsets right and up → −45°
  });
  it("body facing: (0, 0, 1) when the subject faces the camera; null for a degenerate shoulder line", () => {
    close(bodyFacing({ x: 0.2, y: 1.4, z: 0 }, { x: -0.2, y: 1.4, z: 0 }), { x: 0, y: 0, z: 1 });
    close(bodyFacing({ x: 0, y: 1.4, z: -0.2 }, { x: 0, y: 1.4, z: 0.2 }), { x: 1, y: 0, z: 0 }); // turned to its left
    expect(bodyFacing({ x: 0, y: 1, z: 0 }, { x: 0, y: 1.5, z: 0 })).toBeNull();
  });
  it("the frame exposes body facing when both shoulders are visible", () => {
    const f = outputs([rawFrame(0)])[0];
    expect(f.body!.facing).not.toBeNull();
    expect(f.body!.facing!.y).toBe(0);
  });
});

describe("velocity", () => {
  it("estimator: null on the first sample, converges to the true velocity on linear motion", () => {
    const v = new VelocityEstimator(IMAGE_POSITION_FILTER);
    expect(v.update({ x: 0, y: 0, z: 0 }, 0)).toBeNull();
    let last = null;
    for (let i = 1; i <= 90; i++) last = v.update({ x: 0.3 * (i / 30), y: 0, z: 0 }, (i * 1000) / 30); // 0.3 units/s
    expect(last!.x).toBeCloseTo(0.3, 2);
    expect(Math.abs(last!.y)).toBeLessThan(1e-9);
  });
  it("estimator: still jittering point → near-zero velocity", () => {
    const v = new VelocityEstimator(IMAGE_POSITION_FILTER);
    let last = null;
    for (let i = 0; i < 120; i++) last = v.update({ x: 0.5 + (i % 2 ? 0.002 : -0.002), y: 0.5, z: 0 }, (i * 1000) / 30);
    expect(Math.abs(last!.x)).toBeLessThan(0.03);
  });
  it("estimator: a gap longer than the limit restarts the estimate", () => {
    const v = new VelocityEstimator(IMAGE_POSITION_FILTER);
    v.update({ x: 0, y: 0, z: 0 }, 0);
    expect(v.update({ x: 0.01, y: 0, z: 0 }, 33)).not.toBeNull();
    expect(v.update({ x: 0.02, y: 0, z: 0 }, 33 + MAX_VELOCITY_GAP_MS + 1)).toBeNull();
  });

  const moving = (t: number, x: number, opts: { trackId?: number; sessionId?: string } = {}) => {
    const hand = rawHand("right");
    for (const k of Object.values(hand.keypoints)) k.image = { x: k.image.x + x, y: k.image.y };
    hand.track = { ...hand.track, trackId: opts.trackId ?? 2 };
    return rawFrame(t, { hands: [hand], sessionId: opts.sessionId });
  };

  it("frame: null on the first frame of a hand, then image velocity in normalized units / s", () => {
    const frames = outputs(Array.from({ length: 60 }, (_, i) => moving((i * 1000) / 30, 0.2 * (i / 30))));
    expect(frames[0].hands.right!.joints.indexTip.velocity).toBeNull();
    expect(frames[59].hands.right!.joints.indexTip.velocity!.image.x).toBeCloseTo(0.2, 2);
  });

  it("frame: a new hand track id, a new session or an invisible hand restarts velocity", () => {
    const f = outputs([moving(0, 0), moving(33, 0.01), moving(66, 0.02, { trackId: 9 }), moving(99, 0.03, { trackId: 9 }), moving(132, 0.04, { trackId: 9, sessionId: "new" })]);
    expect(f[1].hands.right!.joints.wrist.velocity).not.toBeNull();
    expect(f[2].hands.right!.joints.wrist.velocity).toBeNull(); // track changed
    expect(f[3].hands.right!.joints.wrist.velocity).not.toBeNull();
    expect(f[4].hands.right!.joints.wrist.velocity).toBeNull(); // session changed
  });

  it("frame: body world velocity in m/s from the pelvis-relative position", () => {
    const frames = outputs(Array.from({ length: 60 }, (_, i) => {
      const t = (i * 1000) / 30;
      return rawFrame(t, { body: rawBody({ leftWrist: { x: 0.25 + 0.5 * (t / 1000), y: 0.9, z: 0.1 } }) });
    }));
    expect(frames[0].body!.joints.leftWrist.velocity).toBeNull();
    expect(frames[59].body!.joints.leftWrist.velocity!.world!.x).toBeCloseTo(0.5, 1);
  });
});

describe("imageToViewport", () => {
  const vp = { width: 800, height: 600, sourceWidth: 1280, sourceHeight: 720 };
  it("contain letterboxes (the <video> default)", () => {
    // 1280×720 into 800×600 → drawn 800×450, 75 px bars top and bottom
    expect(imageToViewport({ x: 0, y: 0 }, vp)).toEqual({ x: 0, y: 75 });
    expect(imageToViewport({ x: 1, y: 1 }, vp)).toEqual({ x: 800, y: 525 });
  });
  it("cover crops (points near the edges map outside the element)", () => {
    // drawn 1066.67×600, 133.33 px cropped on each side
    const p = imageToViewport({ x: 0, y: 0.5 }, { ...vp, fit: "cover" });
    expect(p.x).toBeCloseTo(-133.333, 2);
    expect(p.y).toBe(300);
  });
  it("fill stretches; mirrored flips x only (selfie preview) without touching the data", () => {
    expect(imageToViewport({ x: 0.25, y: 0.5 }, { ...vp, fit: "fill" })).toEqual({ x: 200, y: 300 });
    expect(imageToViewport({ x: 0.25, y: 0.5 }, { ...vp, fit: "fill", mirrored: true })).toEqual({ x: 600, y: 300 });
    const point = { x: 0.25, y: 0.5 };
    imageToViewport(point, { ...vp, mirrored: true });
    expect(point).toEqual({ x: 0.25, y: 0.5 });
  });
});
