/**
 * MediaPipe landmark index → our keypoint names.
 *
 * THIS FILE (and the rest of tracking/mediapipe) IS THE ONLY PLACE IN THE
 * APPLICATION WHERE MEDIAPIPE LANDMARK INDICES EXIST.
 *
 * Pose (BlazePose, 33 landmarks): "left"/"right" in MediaPipe's pose names
 * refer to the SUBJECT'S anatomical sides, so they map straight through.
 * Omitted on purpose: inner/outer eye corners (1, 3, 4, 6) and mouth corners
 * (9, 10) — Phase 1 does no face tracking.
 */
import type { BodyKeypointName, HandKeypointName } from "@/tracking/types/keypoints";

export const MP_POSE_LANDMARK_COUNT = 33;
export const MP_HAND_LANDMARK_COUNT = 21;

export const MP_POSE_INDEX: Readonly<Record<BodyKeypointName, number>> = {
  nose: 0,
  leftEye: 2,
  rightEye: 5,
  leftEar: 7,
  rightEar: 8,
  leftShoulder: 11,
  rightShoulder: 12,
  leftElbow: 13,
  rightElbow: 14,
  leftWrist: 15,
  rightWrist: 16,
  leftPinkyKnuckle: 17,
  rightPinkyKnuckle: 18,
  leftIndexKnuckle: 19,
  rightIndexKnuckle: 20,
  leftThumbKnuckle: 21,
  rightThumbKnuckle: 22,
  leftHip: 23,
  rightHip: 24,
  leftKnee: 25,
  rightKnee: 26,
  leftAnkle: 27,
  rightAnkle: 28,
  leftHeel: 29,
  rightHeel: 30,
  leftToe: 31,
  rightToe: 32,
};

export const MP_HAND_INDEX: Readonly<Record<HandKeypointName, number>> = {
  wrist: 0,
  thumbCmc: 1,
  thumbMcp: 2,
  thumbIp: 3,
  thumbTip: 4,
  indexMcp: 5,
  indexPip: 6,
  indexDip: 7,
  indexTip: 8,
  middleMcp: 9,
  middlePip: 10,
  middleDip: 11,
  middleTip: 12,
  ringMcp: 13,
  ringPip: 14,
  ringDip: 15,
  ringTip: 16,
  pinkyMcp: 17,
  pinkyPip: 18,
  pinkyDip: 19,
  pinkyTip: 20,
};

/**
 * Official MediaPipe docs: "handedness is determined assuming the input image
 * is mirrored, i.e., taken with a front-facing/selfie camera with images
 * flipped horizontally. If it is not the case, please swap the handedness
 * output in the application."
 *
 * We always feed the UNMIRRORED camera frame (mirroring is presentation only),
 * so the label must be swapped to obtain the anatomical side.
 */
export const HANDEDNESS_LABELS_ASSUME_MIRRORED_INPUT = true;
