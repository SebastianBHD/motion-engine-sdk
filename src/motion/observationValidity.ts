/**
 * Single definition of "is this observed body joint reliable?" for
 * inspection/diagnostics (and, later, the ML adapters). The observation keeps
 * the raw visibility; this rule is applied on top, never baked in.
 */
import { isFiniteVec3 } from "@/math/vec3";
import { BODY_THRESHOLDS } from "@/tracking/trackingThresholds";
import type { BodyJointName, Joint } from "./types";

/** Tracker visibility at/above which a body joint counts as observed (not a guess). */
export const RELIABLE_BODY_VISIBILITY = BODY_THRESHOLDS.RELIABLE_VISIBILITY;

export const isReliableBodyJoint = (joint: Joint, threshold = RELIABLE_BODY_VISIBILITY): boolean =>
  isFiniteVec3(joint.position) && joint.confidence >= threshold;

/** Measured (non-derived) joints that matter for whole-body actions. */
export const KEY_BODY_JOINTS: BodyJointName[] = [
  "leftEar", "rightEar", "nose",
  "leftShoulder", "rightShoulder", "leftElbow", "rightElbow", "leftWrist", "rightWrist",
  "leftHip", "rightHip", "leftKnee", "rightKnee", "leftAnkle", "rightAnkle",
];
