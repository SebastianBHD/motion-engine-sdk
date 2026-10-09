/**
 * RuntimeBodyAdapter: MotionObservation → CanonicalBodyFrame (BODY_SCHEMA_VERSION 1).
 *
 * Consumes ONLY the unsmoothed observation (never MotionFrame): no hold, no fade,
 * no placeholders. Source-specific policy lives here and nowhere else:
 *
 *  - joint valid  ⇔ finite ∧ visibility ≥ RUNTIME_BODY_MIN_VISIBILITY (same rule as
 *    motion/observationValidity) ∧ the body passed the tracker's plausibility gate.
 *    The gate matters: pose models hallucinate a full body inside a close-up hand
 *    with visibility ≈ 1 (see tests/fixtures/tracker-frames) — visibility alone cannot catch it.
 *  - pelvis / shoulderCenter / head are RECOMPUTED here from measured joints
 *    (hips, shoulders, ears) so the definition does not depend on the normalizer.
 *  - translation = RootMotion.position: the observation's origin is the hip midpoint
 *    and RootMotion is the (approximate, monocular) camera-relative hip midpoint, so
 *    absolute(joint) = joint + root. Valid ⇔ root confidence ≥ RUNTIME_ROOT_MIN_CONFIDENCE.
 *
 * No normalization (origin/scale/yaw) happens here — that is shared preprocessing.
 */
import type { Vec3 } from "@/math/types";
import type { BodyJointName, Joint, MotionObservation } from "@/motion/types";
import type { BodyPlausibilityReason } from "@/tracking/types/RawTrackingFrame";
import { CANONICAL_BODY_JOINTS, type CanonicalBodyJoint } from "../canonical/canonicalBodySpec";
import type { CanonicalBodyFrame, CanonicalPoint } from "../canonical/types";
import { RUNTIME_BODY_MIN_VISIBILITY, RUNTIME_ROOT_MIN_CONFIDENCE } from "../constants";

/** Gate outcomes meaning "this body is not a real person" (vs. merely not visible). */
const IMPLAUSIBLE_BODY: ReadonlySet<BodyPlausibilityReason> = new Set([
  "bodyTooSmall",
  "shouldersInsideHand",
  "handTooLargeForBody",
]);

const ZERO: Vec3 = { x: 0, y: 0, z: 0 };
const finite = (v: Vec3) => Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
const clampConf = (c: number) => (Number.isFinite(c) ? Math.min(1, Math.max(0, c)) : 0);

const INVALID: CanonicalPoint = Object.freeze({ position: ZERO, confidence: 0, valid: false }) as CanonicalPoint;

function measured(j: Joint): CanonicalPoint {
  const ok = finite(j.position);
  return {
    position: ok ? { ...j.position } : { ...ZERO },
    confidence: clampConf(j.confidence),
    valid: ok && j.confidence >= RUNTIME_BODY_MIN_VISIBILITY,
  };
}

/** (a + b) / 2, valid iff both are valid, confidence = min. */
function mean2(a: CanonicalPoint, b: CanonicalPoint): CanonicalPoint {
  return {
    position: {
      x: (a.position.x + b.position.x) / 2,
      y: (a.position.y + b.position.y) / 2,
      z: (a.position.z + b.position.z) / 2,
    },
    confidence: Math.min(a.confidence, b.confidence),
    valid: a.valid && b.valid,
  };
}

/** Canonical joints that are measured runtime joints of the same name. */
const MEASURED: ReadonlyArray<CanonicalBodyJoint & BodyJointName> = [
  "leftShoulder", "leftElbow", "leftWrist", "rightShoulder", "rightElbow", "rightWrist",
  "leftHip", "leftKnee", "leftAnkle", "rightHip", "rightKnee", "rightAnkle",
];

/** The tracker's plausibility gate rejected this step's body (hallucinated / not a real person). */
export function isRuntimeBodyRejected(obs: MotionObservation): BodyPlausibilityReason | null {
  const gate = obs.handAssignment?.body;
  return gate && !gate.plausible && IMPLAUSIBLE_BODY.has(gate.reason) ? gate.reason : null;
}

export function canonicalBodyFromObservation(obs: MotionObservation): CanonicalBodyFrame {
  const base = { timestampMs: obs.timestamp, sequenceId: obs.sessionId };
  const body = obs.body;
  const rejected = body ? isRuntimeBodyRejected(obs) : "noBody";
  if (!body || rejected) {
    return {
      ...base,
      joints: CANONICAL_BODY_JOINTS.map(() => ({ ...INVALID, position: { ...ZERO } })),
      translation: { ...INVALID, position: { ...ZERO } },
      rejectedReason: rejected,
    };
  }

  const m = {} as Record<CanonicalBodyJoint, CanonicalPoint>;
  for (const name of MEASURED) m[name] = measured(body[name]);
  m.pelvis = mean2(m.leftHip, m.rightHip);
  m.shoulderCenter = mean2(m.leftShoulder, m.rightShoulder);
  m.head = mean2(measured(body.leftEar), measured(body.rightEar));

  const root = obs.root;
  const translation: CanonicalPoint =
    root && finite(root.position)
      ? {
          position: { ...root.position },
          confidence: clampConf(root.confidence),
          valid: root.confidence >= RUNTIME_ROOT_MIN_CONFIDENCE,
        }
      : { ...INVALID, position: { ...ZERO } };

  return {
    ...base,
    joints: CANONICAL_BODY_JOINTS.map((name) => m[name]),
    translation,
    rejectedReason: null,
  };
}
