/**
 * Tracker-agnostic keypoint vocabulary. Any tracking provider maps its own
 * output onto these names inside its adapter; nothing downstream ever sees a
 * provider-specific index.
 */

export const BODY_KEYPOINT_NAMES = [
  "nose",
  "leftEye",
  "rightEye",
  "leftEar",
  "rightEar",
  "leftShoulder",
  "rightShoulder",
  "leftElbow",
  "rightElbow",
  "leftWrist",
  "rightWrist",
  "leftPinkyKnuckle",
  "rightPinkyKnuckle",
  "leftIndexKnuckle",
  "rightIndexKnuckle",
  "leftThumbKnuckle",
  "rightThumbKnuckle",
  "leftHip",
  "rightHip",
  "leftKnee",
  "rightKnee",
  "leftAnkle",
  "rightAnkle",
  "leftHeel",
  "rightHeel",
  "leftToe",
  "rightToe",
] as const;
export type BodyKeypointName = (typeof BODY_KEYPOINT_NAMES)[number];

export const HAND_KEYPOINT_NAMES = [
  "wrist",
  "thumbCmc",
  "thumbMcp",
  "thumbIp",
  "thumbTip",
  "indexMcp",
  "indexPip",
  "indexDip",
  "indexTip",
  "middleMcp",
  "middlePip",
  "middleDip",
  "middleTip",
  "ringMcp",
  "ringPip",
  "ringDip",
  "ringTip",
  "pinkyMcp",
  "pinkyPip",
  "pinkyDip",
  "pinkyTip",
] as const;
export type HandKeypointName = (typeof HAND_KEYPOINT_NAMES)[number];
