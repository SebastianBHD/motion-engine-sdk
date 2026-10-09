/**
 * MotionObservation — "what the tracker + normalizer observed at this moment".
 *
 * Canonical axes and units (see motion/canonicalCoordinates.ts), pelvis-relative body,
 * hands anchored at the body wrist — but NOT smoothed and WITHOUT any
 * hold / fade / placeholder continuity. A part that was not observed in this
 * step is `null`. This is the stream the perception models and the public
 * output stage consume.
 *
 * Semantics of confidences:
 *  - body joints: the tracker's per-landmark visibility (MEASURED);
 *    see `isReliableBodyJoint` for the shared validity rule.
 *  - hand joints: NOT per-landmark measurements when
 *    `meta.detection.landmarkConfidenceAvailable` is false (MediaPipe) —
 *    use `meta.quality.valid` and `meta.detection` instead.
 */
import type {
  HandAssignmentDiagnostics,
  HandDetection,
  HandQuality,
  HandSide,
  HandTrackInfo,
  TrackingStepDiagnostics,
} from "@/tracking/types/RawTrackingFrame";
import type { BodyPose } from "./BodyPose";
import type { HandPose } from "./HandPose";
import type { Vec3 } from "@/math/types";

/**
 * Approximate global position of the pelvis, camera-relative, canonical axes,
 * meters. Monocular estimate: x/y are reasonable, z (distance) is a coarse
 * pinhole guess. Not metric depth.
 */
export type RootMotion = {
  position: Vec3;
  confidence: number;
};

/** Where the hand's 3D shape was placed in body space this step. */
export type HandAnchor =
  /** the hand's own image position, scaled by the shoulders (preferred; see handAnchoring.ts) */
  | "imageProjected"
  /** the current body wrist (reliable) */
  | "bodyWrist"
  /** the last reliable body wrist of this session (body wrist unreliable now) */
  | "lastReliableWrist"
  /** no reliable body wrist yet this session: neutral placeholder position */
  | "neutralWrist";

export type HandObservationMeta = {
  side: HandSide;
  detection: HandDetection;
  quality: HandQuality;
  track: HandTrackInfo;
  anchor: HandAnchor;
};

/**
 * All 21 landmarks in canonical axes/meters. The hand's own 3D SHAPE and
 * ORIENTATION are exactly the tracker's hand-model geometry; only its
 * translation is replaced (wrist placed per `meta.anchor`).
 */
export type HandObservation = HandPose & { meta: HandObservationMeta };

export type MotionObservation = {
  /** Capture time of the source video frame, ms (monotonic clock). */
  timestamp: number;
  /** 0, 1, 2, … within the session (gaps never happen; skipped camera frames are simply not processed). */
  frameIndex: number;
  /** Changes whenever tracking (re)starts. */
  sessionId: string;
  body: BodyPose | null;
  root: RootMotion | null;
  leftHand: HandObservation | null;
  rightHand: HandObservation | null;
  /** Measured cost of the tracking step, and whether pose+hands shared one image. */
  diagnostics?: TrackingStepDiagnostics;
  /** Raw detection count, duplicates removed, overlapping pairs kept, body-evidence gate. */
  handAssignment?: HandAssignmentDiagnostics;
};
