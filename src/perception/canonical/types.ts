/**
 * Source-neutral canonical observations (one timestep). Produced by source
 * adapters (runtime: adapters/runtime*.ts; future: NTU / hand datasets),
 * consumed by the shared temporal + normalization code. Nothing here knows
 * which sensor produced the data.
 *
 * Coordinates: canonical axes (right-handed, meters, +X = subject's anatomical
 * left when facing the camera, +Y = up, +Z = toward the camera). Axes are
 * camera-aligned. The ORIGIN of a frame is source-defined (runtime: the pelvis;
 * NTU: the camera) but is the same for the body and the hands of one timestep.
 */
import type { Vec3 } from "@/math/types";

export type CanonicalSide = "left" | "right";

/**
 * `valid` is the ONLY usability signal preprocessing reads. `confidence` is
 * source-specific metadata (MediaPipe visibility, Kinect tracking state, …): kept for
 * debugging/analysis and NEVER a model input (it would reveal the source).
 * The position of an invalid point is unspecified and must not be read.
 */
export type CanonicalPoint = {
  position: Vec3;
  confidence: number;
  valid: boolean;
};

export type CanonicalBodyFrame = {
  /** Capture time, ms. Only differences within one sequence matter. */
  timestampMs: number;
  /** Continuity scope (runtime: sessionId; datasets: one sample). Nothing temporal crosses it. */
  sequenceId: string;
  /** CANONICAL_BODY_JOINTS order, length CANONICAL_BODY_JOINT_COUNT. */
  joints: CanonicalPoint[];
  /**
   * Places this frame's origin in a camera-fixed frame shared by the whole sequence:
   * absolute(joint) = joint.position + translation.position. Invalid when the source
   * has no reliable global position (then no root motion is produced).
   */
  translation: CanonicalPoint;
  /** Why the source rejected the whole body this step (all joints invalid), or null. Metadata only. */
  rejectedReason: string | null;
};

export type CanonicalHandFrame = {
  timestampMs: number;
  sequenceId: string;
  /** Anatomical side of the subject (never the image side). */
  side: CanonicalSide;
  /** A hand was observed AND the source judged its geometry usable. */
  valid: boolean;
  /**
   * CANONICAL_HAND_JOINTS order (21), same axes/origin as the body frame of the same
   * timestep; null when no hand was observed.
   */
  joints: Vec3[] | null;
  /**
   * The hand's translation is a real observation in the body frame (so a
   * body-relative wrist can be computed). False when the source only placed the
   * hand at a remembered or placeholder position.
   */
  placedInBodyFrame: boolean;
  /** Source track identity (same physical hand); null if the source has none. Interpolation never crosses ids. */
  trackId: number | null;
};
