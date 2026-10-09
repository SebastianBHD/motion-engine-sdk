/**
 * MediaPipe result structures → RawTrackingFrame.
 *
 * Responsibilities (and the only place they are handled):
 *  - landmark index → keypoint name
 *  - MediaPipe axis convention → canonical axes
 *  - MediaPipe handedness convention → anatomical classifier side + its score
 *
 * Side resolution (temporal) and quality checks are tracker-agnostic and live
 * in tracking/HandSideTracker.ts and tracking/handQuality.ts.
 *
 * Pure functions: no MediaPipe runtime import, only structural input types,
 * so this module is unit-testable with synthetic landmarks.
 */
import { fromCameraOpticalFrame } from "@/motion/canonicalCoordinates";
import type { HandCandidate } from "@/tracking/handAssignment";
import { assessHandQuality } from "@/tracking/handQuality";
import { HandSideTracker } from "@/tracking/HandSideTracker";
import {
  BODY_KEYPOINT_NAMES,
  HAND_KEYPOINT_NAMES,
  type BodyKeypointName,
  type HandKeypointName,
} from "@/tracking/types/keypoints";
import type {
  FrameContext,
  RawBody,
  RawKeypoint,
  RawTrackingFrame,
  TrackingStepDiagnostics,
} from "@/tracking/types/RawTrackingFrame";
import {
  HANDEDNESS_LABELS_ASSUME_MIRRORED_INPUT,
  MP_HAND_INDEX,
  MP_HAND_LANDMARK_COUNT,
  MP_POSE_INDEX,
  MP_POSE_LANDMARK_COUNT,
} from "./landmarkMapping";

/** Structural subset of MediaPipe's NormalizedLandmark / Landmark. */
export type MPLandmark = { x: number; y: number; z: number; visibility?: number };
export type MPCategory = { categoryName: string; score: number };

export type MPPoseResult = { landmarks: MPLandmark[][]; worldLandmarks: MPLandmark[][] };
export type MPHandResult = {
  landmarks: MPLandmark[][];
  worldLandmarks: MPLandmark[][];
  handedness: MPCategory[][];
};

const finite = (v: number | undefined, fallback = 0) => (typeof v === "number" && Number.isFinite(v) ? v : fallback);
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

/**
 * MediaPipe world landmarks (pose: origin at hip midpoint; hand: origin at the
 * hand's geometric center) are in meters with the camera optical axes
 * (x image-right, y image-down, z away from camera).
 */
function toKeypoint(image: MPLandmark, world: MPLandmark, confidence: number): RawKeypoint {
  // RawTrackingFrame coordinates stay finite (placeholder 0); the image defect is recorded explicitly.
  return {
    image: { x: finite(image.x), y: finite(image.y) },
    world: fromCameraOpticalFrame({ x: finite(world.x), y: finite(world.y), z: finite(world.z) }),
    confidence: clamp01(finite(confidence)),
    imageFinite: Number.isFinite(image.x) && Number.isFinite(image.y),
  };
}

export function adaptPose(result: MPPoseResult): RawBody | null {
  const image = result.landmarks[0];
  const world = result.worldLandmarks[0];
  if (!image || !world || image.length < MP_POSE_LANDMARK_COUNT || world.length < MP_POSE_LANDMARK_COUNT) {
    return null;
  }
  const keypoints = {} as Record<BodyKeypointName, RawKeypoint>;
  let sum = 0;
  for (const name of BODY_KEYPOINT_NAMES) {
    const i = MP_POSE_INDEX[name];
    keypoints[name] = toKeypoint(image[i], world[i], finite(image[i].visibility));
    sum += keypoints[name].confidence;
  }
  // Pose presence is not exposed per result; the torso's visibility is a good proxy.
  const torso = ["leftShoulder", "rightShoulder", "leftHip", "rightHip"] as const;
  const torsoScore = torso.reduce((acc, n) => acc + keypoints[n].confidence, 0) / torso.length;
  return { keypoints, score: clamp01(0.5 * torsoScore + (0.5 * sum) / BODY_KEYPOINT_NAMES.length) };
}

/** MediaPipe's label is relative to an assumed-mirrored image; convert to anatomical. */
export function anatomicalSideFromLabel(label: string): "left" | "right" | null {
  const l = label.toLowerCase();
  if (l !== "left" && l !== "right") return null;
  if (!HANDEDNESS_LABELS_ASSUME_MIRRORED_INPUT) return l;
  return l === "left" ? "right" : "left";
}

export function adaptHands(result: MPHandResult, image: { width: number; height: number }): HandCandidate[] {
  const out: HandCandidate[] = [];
  for (let h = 0; h < result.landmarks.length; h++) {
    const imageLm = result.landmarks[h];
    const world = result.worldLandmarks[h];
    const category = result.handedness[h]?.[0];
    if (!imageLm || !world || imageLm.length < MP_HAND_LANDMARK_COUNT || world.length < MP_HAND_LANDMARK_COUNT) {
      continue;
    }
    // MediaPipe's hand landmarker exposes no per-landmark visibility/presence
    // and no hand presence score: every landmark of a returned hand gets 1
    // ("belongs to a detected hand"), flagged via landmarkConfidenceAvailable.
    const keypoints = {} as Record<HandKeypointName, RawKeypoint>;
    let rawFinite = true;
    for (const name of HAND_KEYPOINT_NAMES) {
      const i = MP_HAND_INDEX[name];
      const im = imageLm[i];
      const wo = world[i];
      rawFinite &&= [im.x, im.y, wo.x, wo.y, wo.z].every(Number.isFinite);
      keypoints[name] = toKeypoint(im, wo, 1);
    }
    const classifierSide = category ? anatomicalSideFromLabel(category.categoryName) : null;
    const quality = assessHandQuality(keypoints, image);
    if (!rawFinite && quality.finite) {
      // toKeypoint replaced non-finite values by 0; the hand is still unusable.
      quality.finite = false;
      quality.geometryOk = false;
      quality.valid = false;
      quality.issues.unshift("nonFinite");
    }
    out.push({
      keypoints,
      score: 1,
      detection: {
        classifierSide,
        classifierScore: classifierSide && Number.isFinite(category?.score) ? clamp01(category!.score) : null,
        landmarkConfidenceAvailable: false,
      },
      quality,
    });
  }
  return out;
}

/**
 * Converts one step's MediaPipe results. Hand sides come from the (stateful)
 * `sideTracker`, which must persist across the frames of a session.
 */
export function adaptMediaPipeResults(
  context: FrameContext,
  image: { width: number; height: number },
  pose: MPPoseResult | null,
  hands: MPHandResult | null,
  sideTracker: HandSideTracker,
  diagnostics?: TrackingStepDiagnostics,
): RawTrackingFrame {
  const body = pose ? adaptPose(pose) : null;
  const candidates = hands ? adaptHands(hands, image) : [];
  const assigned = sideTracker.assign(candidates, body, context.timestamp, image);
  return {
    ...context,
    image,
    body,
    hands: assigned,
    handAssignment: sideTracker.lastDiagnostics,
    ...(diagnostics ? { diagnostics } : {}),
  };
}
