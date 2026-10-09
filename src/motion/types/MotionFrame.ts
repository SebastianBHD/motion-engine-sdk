import type { Vec3 } from "./Joint";
import type { BodyPose } from "./BodyPose";
import type { HandPose } from "./HandPose";

export const MOTION_FRAME_SCHEMA_VERSION = 1 as const;

/**
 * TRACKING  – body observed now with good confidence.
 * PARTIAL   – body observed but degraded (low confidence, or briefly held).
 * LOST      – no body observation beyond the hold window; the pose is fading
 *             toward "unknown" (confidences decaying to 0).
 */
export type TrackingState = "tracking" | "partial" | "lost";

export type TrackingStatus = {
  state: TrackingState;
  bodyConfidence: number;
  leftHandConfidence: number;
  rightHandConfidence: number;
  /** Milliseconds since the body/hands were last actually observed (0 = this frame, −1 = never). */
  bodyAgeMs: number;
  leftHandAgeMs: number;
  rightHandAgeMs: number;
};

/**
 * Approximate global position of the pelvis, camera-relative, canonical axes,
 * meters. Monocular estimate: x/y are reasonable, z (distance) is a coarse
 * pinhole guess. Useful for jumps / stepping sideways; not for metric depth.
 */
export type RootMotion = {
  position: Vec3;
  confidence: number;
};

/**
 * THE DOMAIN CONTRACT between perception and every consumer.
 *
 * - Tracker-independent: no MediaPipe types, indices or conventions.
 * - Renderer-independent: no three.js objects.
 * - Plain data: `JSON.stringify(frame)` round-trips losslessly.
 * - Canonical coordinates: see `motion/canonicalCoordinates.ts`.
 */
export type MotionFrame = {
  schemaVersion: typeof MOTION_FRAME_SCHEMA_VERSION;
  /** Capture time of the source video frame, milliseconds (monotonic clock). */
  timestamp: number;
  root: RootMotion;
  body: BodyPose;
  leftHand: HandPose | null;
  rightHand: HandPose | null;
  tracking: TrackingStatus;
};
