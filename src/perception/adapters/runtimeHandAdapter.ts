/**
 * RuntimeHandAdapter: MotionObservation → CanonicalHandFrame (HAND_SCHEMA_VERSION 1), per side.
 *
 *  - joints: all 21 observed landmarks by NAME, in CANONICAL_HAND_JOINTS order, in the
 *    observation's body space (the tracker's exact hand shape and orientation; only the
 *    translation was set by the normalizer).
 *  - valid ⇔ a hand was observed ∧ its quality checks passed (`meta.quality.valid`) ∧ finite.
 *    MediaPipe has no per-landmark confidence, so validity is per hand, never per landmark.
 *  - placedInBodyFrame ⇔ the translation is a real observation — anchor `imageProjected`
 *    or `bodyWrist` — and the body was not rejected as hallucinated. `lastReliableWrist`
 *    and `neutralWrist` are remembered/placeholder positions: shape and orientation stay
 *    usable, the body-relative wrist does not.
 *  - side = anatomical side resolved by the tracker; trackId = physical-hand identity.
 */
import type { Vec3 } from "@/math/types";
import type { HandAnchor, HandObservation, Joint, MotionObservation } from "@/motion/types";
import { CANONICAL_HAND_JOINTS, type CanonicalHandJoint } from "../canonical/canonicalHandSpec";
import type { CanonicalHandFrame, CanonicalSide } from "../canonical/types";
import { isRuntimeBodyRejected } from "./runtimeBodyAdapter";

const PLACED_ANCHORS: ReadonlySet<HandAnchor> = new Set(["imageProjected", "bodyWrist"]);

const SOURCE: Record<CanonicalHandJoint, (h: HandObservation) => Joint> = {
  wrist: (h) => h.wrist,
  thumbCmc: (h) => h.thumb.cmc,
  thumbMcp: (h) => h.thumb.mcp,
  thumbIp: (h) => h.thumb.ip,
  thumbTip: (h) => h.thumb.tip,
  indexMcp: (h) => h.index.mcp,
  indexPip: (h) => h.index.pip,
  indexDip: (h) => h.index.dip,
  indexTip: (h) => h.index.tip,
  middleMcp: (h) => h.middle.mcp,
  middlePip: (h) => h.middle.pip,
  middleDip: (h) => h.middle.dip,
  middleTip: (h) => h.middle.tip,
  ringMcp: (h) => h.ring.mcp,
  ringPip: (h) => h.ring.pip,
  ringDip: (h) => h.ring.dip,
  ringTip: (h) => h.ring.tip,
  pinkyMcp: (h) => h.pinky.mcp,
  pinkyPip: (h) => h.pinky.pip,
  pinkyDip: (h) => h.pinky.dip,
  pinkyTip: (h) => h.pinky.tip,
};

const finite = (v: Vec3) => Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);

export function canonicalHandFromObservation(obs: MotionObservation, side: CanonicalSide): CanonicalHandFrame {
  const base = { timestampMs: obs.timestamp, sequenceId: obs.sessionId, side };
  const hand = side === "left" ? obs.leftHand : obs.rightHand;
  if (!hand) return { ...base, valid: false, joints: null, placedInBodyFrame: false, trackId: null };

  const joints = CANONICAL_HAND_JOINTS.map((name) => ({ ...SOURCE[name](hand).position }));
  const allFinite = joints.every(finite);
  return {
    ...base,
    valid: allFinite && hand.meta.quality.valid,
    joints,
    placedInBodyFrame: allFinite && PLACED_ANCHORS.has(hand.meta.anchor) && !!obs.body && !isRuntimeBodyRejected(obs),
    trackId: hand.meta.track.trackId,
  };
}
