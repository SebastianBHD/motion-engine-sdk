/**
 * RuntimeHand2DAdapter: RawTrackingFrame → CanonicalHand2DFrame (HAND_2D_SCHEMA_VERSION 1).
 *
 *  - Reads ONLY `hands[i].keypoints[name].image` (+ its source-neutral `imageFinite` flag): the
 *    tracker's image-normalized landmarks of the UNMIRRORED source frame (preview mirroring is
 *    presentation-only and never reaches this data). A keypoint the provider reported as non-finite
 *    is restored to NaN, so the shared validity rule rejects the hand ("nonFinite").
 *    Mapped by our keypoint NAME into CANONICAL_HAND_JOINTS order; no provider index exists here.
 *  - Ignores world coordinates, depth, the resolved anatomical side, classifier handedness, track
 *    info, per-landmark confidence and the tracker's own quality verdict: none of them can be
 *    reproduced from a dataset annotation, so none may influence the model input. Model validity is
 *    the shared CanonicalHand2D rule only.
 *  - Every reported hand is represented (≤ 2: the tracker keeps at most one per side). Slot order
 *    is assigned later by preprocessing from wrist image x, never from `side`.
 *  - Does NOT read MotionObservation / MotionFrame / the 3D CanonicalHand path.
 */
import type { RawHand, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { canonicalHand2D, canonicalHand2DFrame, type CanonicalHand2D, type CanonicalHand2DFrame } from "../canonical/canonicalHand2D";
import { CANONICAL_HAND_JOINTS, type CanonicalHandJoint } from "../canonical/canonicalHandSpec";

/** Our canonical joint name → the tracking layer's (provider-neutral) keypoint name. Same vocabulary. */
const KEYPOINT: Record<CanonicalHandJoint, keyof RawHand["keypoints"]> = {
  wrist: "wrist",
  thumbCmc: "thumbCmc",
  thumbMcp: "thumbMcp",
  thumbIp: "thumbIp",
  thumbTip: "thumbTip",
  indexMcp: "indexMcp",
  indexPip: "indexPip",
  indexDip: "indexDip",
  indexTip: "indexTip",
  middleMcp: "middleMcp",
  middlePip: "middlePip",
  middleDip: "middleDip",
  middleTip: "middleTip",
  ringMcp: "ringMcp",
  ringPip: "ringPip",
  ringDip: "ringDip",
  ringTip: "ringTip",
  pinkyMcp: "pinkyMcp",
  pinkyPip: "pinkyPip",
  pinkyDip: "pinkyDip",
  pinkyTip: "pinkyTip",
};

export function runtimeSampleId(raw: Pick<RawTrackingFrame, "sessionId" | "frameIndex">): string {
  return `${raw.sessionId}#${raw.frameIndex}`;
}

export function canonicalHand2DFromRawHand(hand: Pick<RawHand, "keypoints">): CanonicalHand2D {
  // A missing keypoint, or one whose provider image value was non-finite (`imageFinite: false`: the
  // tracking layer keeps a finite placeholder there), becomes NaN again and fails the shared validity
  // rule as "nonFinite" — exactly as the same defect in a dataset annotation does.
  return canonicalHand2D(
    CANONICAL_HAND_JOINTS.map((name) => {
      const keypoint = hand.keypoints[KEYPOINT[name]];
      if (!keypoint || keypoint.imageFinite === false) return { x: Number.NaN, y: Number.NaN };
      return { x: keypoint.image.x, y: keypoint.image.y };
    }),
  );
}

export function canonicalHand2DFromRawFrame(raw: RawTrackingFrame): CanonicalHand2DFrame {
  return canonicalHand2DFrame(runtimeSampleId(raw), raw.hands.map(canonicalHand2DFromRawHand));
}
