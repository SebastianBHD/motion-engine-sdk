/** Tracker-agnostic hand candidates / bodies placed in image space, for side-tracking tests. */
import type { Vec2 } from "@/math/types";
import { createNeutralHandPose } from "@/motion/neutral";
import { handJointList } from "@/motion/topology";
import type { HandCandidate } from "@/tracking/handAssignment";
import { assessHandQuality } from "@/tracking/handQuality";
import { BODY_KEYPOINT_NAMES, HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import type { HandSide, RawBody, RawHand, RawKeypoint } from "@/tracking/types/RawTrackingFrame";

export const IMAGE = { width: 1280, height: 720 };

/**
 * A plausible open hand whose wrist is at `wrist` (normalized, unmirrored image).
 * `scale` enlarges it in the image (≈0.18·scale of the image); `fingersUp` points the fingers up.
 */
export function candidate(
  wrist: Vec2,
  classifierSide: HandSide | null = null,
  classifierScore = 0.9,
  opts: { scale?: number; fingersUp?: boolean; mirror?: boolean } = {},
): HandCandidate {
  const k = opts.scale ?? 1;
  const up = opts.fingersUp ? -1 : 1;
  const mx = opts.mirror ? -1 : 1; // mirror image of the hand (a LEFT hand vs the default RIGHT shape)
  const joints = handJointList(createNeutralHandPose("right"));
  const w0 = joints[0].position;
  const keypoints = {} as RawHand["keypoints"];
  HAND_KEYPOINT_NAMES.forEach((name, i) => {
    const d = { x: mx * (joints[i].position.x - w0.x), y: joints[i].position.y - w0.y, z: joints[i].position.z - w0.z };
    keypoints[name] = { image: { x: wrist.x + k * d.x, y: wrist.y - up * k * d.y }, world: d, confidence: 1 };
  });
  return {
    keypoints,
    score: 1,
    detection: {
      classifierSide,
      classifierScore: classifierSide ? classifierScore : null,
      landmarkConfidenceAvailable: false,
    },
    quality: assessHandQuality(keypoints, IMAGE),
  };
}

/** Places body hand keypoints (wrist + knuckles) for one side, with a visibility. */
export function setBodyHand(body: RawBody, side: HandSide, pts: { wrist: Vec2; index?: Vec2; pinky?: Vec2; thumb?: Vec2 }, visibility: number) {
  const s = side;
  const put = (name: keyof RawBody["keypoints"], p?: Vec2) => {
    if (p) body.keypoints[name] = { image: p, world: { x: 0, y: 0, z: 0 }, confidence: visibility };
  };
  put(`${s}Wrist`, pts.wrist);
  put(`${s}IndexKnuckle`, pts.index);
  put(`${s}PinkyKnuckle`, pts.pinky);
  put(`${s}ThumbKnuckle`, pts.thumb);
  return body;
}

/** Body with only its wrists placed (image); `visibility` applies to both wrists. */
export function bodyWithWrists(left: Vec2, right: Vec2, visibility = 0.95): RawBody {
  const keypoints = {} as RawBody["keypoints"];
  for (const name of BODY_KEYPOINT_NAMES) {
    keypoints[name] = { image: { x: 0.5, y: 0.5 }, world: { x: 0, y: 0, z: 0 }, confidence: 0.9 } as RawKeypoint;
  }
  // A plausible upper body: shoulders level, ~0.43 image heights apart (see BODY_PLAUSIBILITY).
  keypoints.leftShoulder = { image: { x: 0.62, y: 0.35 }, world: { x: 0.18, y: 0.5, z: 0 }, confidence: 0.98 };
  keypoints.rightShoulder = { image: { x: 0.38, y: 0.35 }, world: { x: -0.18, y: 0.5, z: 0 }, confidence: 0.98 };
  // The body model's coarse hand points sit on the wrist, with the wrist's visibility.
  for (const [side, p] of [["left", left], ["right", right]] as const) {
    for (const n of ["Wrist", "IndexKnuckle", "PinkyKnuckle", "ThumbKnuckle"] as const) {
      keypoints[`${side}${n}`] = { image: { ...p }, world: { x: side === "left" ? 0.2 : -0.2, y: 0, z: 0 }, confidence: visibility };
    }
  }
  return { keypoints, score: 0.9 };
}
