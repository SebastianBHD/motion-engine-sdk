/**
 * CanonicalHand2D V1 (HAND_2D_SCHEMA_VERSION 1) — the image-space hand DATA CONTRACT of the
 * hand-gesture branch. Not a model: the single representation that both the dataset adapter
 * (HaGRID) and the runtime adapter (RawTrackingFrame) produce, so training and live inference
 * run the same preprocessing on the same kind of numbers.
 *
 *  - Joints: the existing 21-name contract (CANONICAL_HAND_JOINTS order). Sources map by NAME.
 *  - Coordinates: image-normalized, x / imageWidth (right), y / imageHeight (DOWN), origin at the
 *    top-left of the UNMIRRORED source image. Values outside [0, 1] are real (hand partly outside
 *    the image) and are never clamped. No z, no confidence, no handedness, no body.
 *  - Validity: one shared rule (below) that uses only the 21 [x, y] points, so it can be
 *    reproduced identically from a dataset annotation and from a live tracker.
 *
 * Independent of the 3D CanonicalHand (canonical/types.ts, HAND_SCHEMA_VERSION), which is unchanged.
 */
import type { Vec2 } from "@/math/types";
import { CANONICAL_HAND_JOINT_COUNT, HAND_JOINT_INDEX } from "./canonicalHandSpec";

/** Every constant of the CanonicalHand2D validity rule (HAND_2D_SCHEMA_VERSION 1). */
export const HAND_2D = Object.freeze({
  /** A frame represents at most this many hands. */
  MAX_HANDS: 2,
  /**
   * Absolute guard against a collapsed palm, in image-normalized units (≈ 0.1 px on a 1080 px
   * image). Not a "hand too small" quality filter: real palms are ≈ 0.01–0.2.
   */
  MIN_PALM_SCALE: 1e-4,
  /**
   * |wrist → middleMcp| must be at least this × palm scale: it is the axis of the R1 palm frame,
   * and its direction is numerically meaningless when it is much shorter than the palm.
   */
  MIN_LONG_AXIS_RATIO: 0.25,
});

export type Hand2DInvalidReason = "wrongJointCount" | "nonFinite" | "palmScaleDegenerate" | "palmAxisDegenerate";

export type CanonicalHand2D = {
  /** CANONICAL_HAND_JOINTS order, image-normalized (see module docs). Exactly 21 when valid. */
  joints: readonly Vec2[];
  /** The shared validity rule passed. The ONLY usability signal preprocessing reads. */
  valid: boolean;
  invalidReason: Hand2DInvalidReason | null;
};

export type CanonicalHand2DFrame = {
  /** Source-defined identity (runtime: `${sessionId}#${frameIndex}`, HaGRID: image id). Metadata only. */
  sampleId: string;
  /**
   * The 0–2 hands intentionally represented by this sample. Their order carries NO meaning:
   * preprocessing assigns model slots (hand2DFeatures.ts).
   */
  hands: readonly CanonicalHand2D[];
};

const { wrist: W, indexMcp: I, middleMcp: M, ringMcp: R, pinkyMcp: P } = HAND_JOINT_INDEX;

/** |v| = sqrt(x² + y²) (explicit formula, not hypot, so a NumPy port matches operation by operation). */
export const norm2 = (v: Vec2): number => Math.sqrt(v.x * v.x + v.y * v.y);

/**
 * 2D palm scale: s = (|d₅| + |d₉| + |d₁₃| + |d₁₇|) / 4, d_i = p_i − p_wrist (image-normalized units).
 * Assumes 21 finite joints.
 */
export function hand2DPalmScale(joints: readonly Vec2[]): number {
  const w = joints[W];
  const d = (i: number) => norm2({ x: joints[i].x - w.x, y: joints[i].y - w.y });
  return (d(I) + d(M) + d(R) + d(P)) / 4;
}

/** The shared validity rule. First failing check wins (order: count, finite, palm scale, palm axis). */
export function hand2DInvalidReason(joints: readonly Vec2[]): Hand2DInvalidReason | null {
  if (joints.length !== CANONICAL_HAND_JOINT_COUNT) return "wrongJointCount";
  if (!joints.every((p) => p !== undefined && p !== null && Number.isFinite(p.x) && Number.isFinite(p.y))) return "nonFinite";
  const s = hand2DPalmScale(joints);
  if (!(s >= HAND_2D.MIN_PALM_SCALE)) return "palmScaleDegenerate";
  const axis = norm2({ x: joints[M].x - joints[W].x, y: joints[M].y - joints[W].y });
  if (!(axis >= HAND_2D.MIN_LONG_AXIS_RATIO * s)) return "palmAxisDegenerate";
  return null;
}

/**
 * The ONLY way to build a CanonicalHand2D: copies the points as given (no clamping, no rounding)
 * and applies the shared validity rule. `joints` must already be in CANONICAL_HAND_JOINTS order.
 */
export function canonicalHand2D(joints: readonly Vec2[]): CanonicalHand2D {
  // Array.from visits holes of a sparse array (map would skip them): a missing joint becomes NaN.
  const copy = Array.from(joints, (p) => ({ x: p?.x ?? Number.NaN, y: p?.y ?? Number.NaN }));
  const invalidReason = hand2DInvalidReason(copy);
  return { joints: copy, valid: invalidReason === null, invalidReason };
}

export function canonicalHand2DFrame(sampleId: string, hands: readonly CanonicalHand2D[]): CanonicalHand2DFrame {
  if (hands.length > HAND_2D.MAX_HANDS) {
    throw new Error(`CanonicalHand2DFrame: ${hands.length} hands (max ${HAND_2D.MAX_HANDS})`);
  }
  return { sampleId, hands: [...hands] };
}
