/** Tracker-agnostic RawTrackingFrame fixtures built from canonical positions. */
import type { Vec3 } from "@/math/types";
import { createNeutralBodyPose, createNeutralHandPose } from "@/motion/neutral";
import { handJointList } from "@/motion/topology";
import { BODY_KEYPOINT_NAMES, HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import { assessHandQuality } from "@/tracking/handQuality";
import type { RawBody, RawHand, RawKeypoint, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";

/** Orthographic, isotropic projection of a (pelvis-relative) world point into the 1280×720 test image. */
const PX_PER_M = 288;
export const imageOf = (w: Vec3, offset: Vec3 = { x: 0, y: 0, z: 0 }) => ({
  x: 0.5 + ((w.x - offset.x) * PX_PER_M) / 1280,
  y: 0.5 - ((w.y - offset.y) * PX_PER_M) / 720,
});

const kp = (world: Vec3, confidence = 0.95): RawKeypoint => ({
  image: { x: 0.5 - world.x * 0.4, y: 0.5 - world.y * 0.4 },
  world,
  confidence,
});

/** Standing neutral body; `offset` shifts the tracker's world origin (should be normalized away). */
export function rawBody(overrides: Partial<Record<string, Vec3>> = {}, offset: Vec3 = { x: 0, y: 0, z: 0 }): RawBody {
  const neutral = createNeutralBodyPose();
  const keypoints = {} as RawBody["keypoints"];
  for (const name of BODY_KEYPOINT_NAMES) {
    const p = overrides[name] ?? neutral[name].position;
    keypoints[name] = kp({ x: p.x + offset.x, y: p.y + offset.y, z: p.z + offset.z });
  }
  // Image coordinates consistent with an unmirrored camera (subject's left → image right),
  // isotropic in pixels (1280×720): 1 m = 288 px on both axes.
  for (const name of BODY_KEYPOINT_NAMES) {
    keypoints[name].image = imageOf(keypoints[name].world, offset);
  }
  return { keypoints, score: 0.95 };
}

/**
 * Relaxed hand in the tracker's own hand-centered origin (deliberately not at
 * the wrist). Its IMAGE landmarks are consistent with the neutral body: the
 * hand's wrist projects exactly onto the body wrist of that side.
 */
export function rawHand(side: "left" | "right", origin: Vec3 = { x: 0.3, y: -0.2, z: 0.1 }): RawHand {
  const neutral = createNeutralHandPose(side);
  const joints = handJointList(neutral);
  const center = joints[9].position; // somewhere mid-palm; any origin works
  const keypoints = {} as RawHand["keypoints"];
  HAND_KEYPOINT_NAMES.forEach((name, i) => {
    const p = joints[i].position; // canonical, body space (neutral pose)
    keypoints[name] = {
      image: imageOf(p),
      world: { x: p.x - center.x + origin.x, y: p.y - center.y + origin.y, z: p.z - center.z + origin.z },
      confidence: 1,
    };
  });
  return {
    side,
    keypoints,
    score: 1,
    detection: { classifierSide: side, classifierScore: 0.95, landmarkConfidenceAvailable: false },
    quality: assessHandQuality(keypoints, { width: 1280, height: 720 }),
    track: { trackId: side === "left" ? 1 : 2, sideMethod: "classifier", trackAgeFrames: 1, sideSwitched: false },
  };
}

export function rawFrame(timestamp: number, parts: Partial<Omit<RawTrackingFrame, "timestamp">> = {}): RawTrackingFrame {
  return {
    timestamp,
    frameIndex: parts.frameIndex ?? Math.round(timestamp / 33),
    sessionId: parts.sessionId ?? "test-session",
    image: { width: 1280, height: 720 },
    body: parts.body === undefined ? rawBody() : parts.body,
    hands: parts.hands ?? [],
  };
}
