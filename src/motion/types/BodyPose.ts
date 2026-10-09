import type { Joint } from "./Joint";

/**
 * Ordered list of body joints. The order is part of the contract: future ML
 * preprocessing flattens BodyPose in exactly this order.
 *
 * `left*` / `right*` are always the SUBJECT'S ANATOMICAL sides — never the side
 * of the image they appear on, and never affected by preview mirroring.
 */
export const BODY_JOINT_NAMES = [
  // Axial skeleton. pelvis is measured (hip midpoint); spine, chest and neck
  // are interpolated along the pelvis→shoulder-midpoint line; head is the ear
  // midpoint.
  "pelvis",
  "spine",
  "chest",
  "neck",
  "head",
  // Coarse head keypoints used for head orientation (not face tracking).
  "nose",
  "leftEye",
  "rightEye",
  "leftEar",
  "rightEar",
  // Arms.
  "leftShoulder",
  "leftElbow",
  "leftWrist",
  "rightShoulder",
  "rightElbow",
  "rightWrist",
  // Coarse hand keypoints from the body model (useful when hand tracking drops).
  "leftIndexKnuckle",
  "leftPinkyKnuckle",
  "leftThumbKnuckle",
  "rightIndexKnuckle",
  "rightPinkyKnuckle",
  "rightThumbKnuckle",
  // Legs.
  "leftHip",
  "leftKnee",
  "leftAnkle",
  "leftHeel",
  "leftToe",
  "rightHip",
  "rightKnee",
  "rightAnkle",
  "rightHeel",
  "rightToe",
] as const;

export type BodyJointName = (typeof BODY_JOINT_NAMES)[number];

/**
 * Full-body pose. Positions are canonical meters RELATIVE TO THE PELVIS
 * (pelvis ≈ origin), so the representation does not depend on where the
 * person stands in the image. Global translation lives in `MotionObservation.root`.
 */
export type BodyPose = Record<BodyJointName, Joint>;
