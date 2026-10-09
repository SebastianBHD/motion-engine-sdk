import type { Vec2, Vec3 } from "@/math/types";
import type { BodyKeypointName, HandKeypointName } from "./keypoints";

/**
 * A single keypoint as delivered by a tracker adapter.
 *
 * - `image`: normalized [0, 1] coordinates in the UNMIRRORED source frame
 *   (x right, y down). Values outside [0, 1] mean the tracker placed the point
 *   outside the image. Used for the 2D overlay, root estimation, hand-side
 *   assignment and hand truncation checks.
 * - `world`: meters, already in CANONICAL AXES (see motion/canonicalCoordinates.ts), but
 *   with the tracker's own origin (body: tracker-defined body center; hand:
 *   tracker-defined hand center). Origins are unified by the MotionNormalizer.
 * - `confidence` ∈ [0, 1]. BODY: the provider's per-landmark visibility
 *   (measured). HAND: see `HandDetection.landmarkConfidenceAvailable` — when
 *   false (MediaPipe), every landmark of a detected hand carries 1, meaning
 *   "belongs to a detected hand", NOT a per-landmark measurement.
 */
export type RawKeypoint = {
  image: Vec2;
  world: Vec3;
  confidence: number;
  /**
   * Whether the provider's IMAGE coordinate for this keypoint was finite. Coordinates in a
   * RawTrackingFrame are always finite numbers (downstream tracking/normalization/overlay code
   * relies on it), so a provider that returns NaN/±∞ gets a finite placeholder in `image` — and
   * `imageFinite: false` records that the placeholder is NOT a measurement. Consumers that turn
   * image keypoints into model inputs must treat such a keypoint as missing. A tracker adapter
   * that substitutes placeholders MUST set this; absent ⇔ the provider's image values were finite.
   */
  imageFinite?: boolean;
};

export type RawBody = {
  keypoints: Record<BodyKeypointName, RawKeypoint>;
  score: number;
};

export type HandSide = "left" | "right";

/** What the provider actually reported about a detected hand (MEASURED values only). */
export type HandDetection = {
  /**
   * Anatomical side suggested by the provider's handedness classifier,
   * already converted from the provider's own convention. null = no label.
   */
  classifierSide: HandSide | null;
  /** The classifier's probability for `classifierSide` (MediaPipe: ≥ 0.5). null = not supplied. */
  classifierScore: number | null;
  /** Whether per-landmark confidences are real measurements (MediaPipe hands: false). */
  landmarkConfidenceAvailable: boolean;
};

export type HandQualityIssue =
  | "nonFinite"
  | "palmScaleOutOfRange"
  | "palmCollapsed"
  | "segmentImplausible"
  | "truncated"
  | "severelyTruncated"
  | "tooSmall";

/** Deterministic, gesture-agnostic quality checks DERIVED from the landmarks (see tracking/handQuality.ts). */
export type HandQuality = {
  /** Every image and world coordinate is finite. */
  finite: boolean;
  /** Mean wrist→{index,middle,ring,pinky} MCP distance in world meters (0 if not finite). */
  palmScale: number;
  /** Hand bounding-box diagonal in the image, as a fraction of image height. */
  imageSize: number;
  /** Number of the 21 landmarks placed outside the image. */
  outsideCount: number;
  /** At least one landmark is outside the image. */
  truncated: boolean;
  /** Palm landmarks outside the image, or too many landmarks outside. */
  severelyTruncated: boolean;
  /** Bounding box below the minimum usable size. */
  tooSmall: boolean;
  /** Finite and anatomically non-degenerate world geometry. */
  geometryOk: boolean;
  /** Overall usability: geometryOk ∧ ¬severelyTruncated ∧ ¬tooSmall. */
  valid: boolean;
  issues: HandQualityIssue[];
};

/**
 * How the anatomical side was decided this frame:
 *  body          — proximity to the body model's wrists (strongest evidence)
 *  classifier    — provider handedness label (converted to anatomical)
 *  imagePosition — no other evidence: image side of an unmirrored frame
 *  track         — kept from the existing temporal track (hysteresis)
 *  conflict      — forced to the other side because another hand won that side
 */
export type HandSideMethod = "body" | "classifier" | "imagePosition" | "track" | "conflict";

/** Temporal hand-track bookkeeping DERIVED by the side tracker (see tracking/HandSideTracker.ts). */
export type HandTrackInfo = {
  /** Stable id while the same physical hand is followed; new id after a timeout. */
  trackId: number;
  sideMethod: HandSideMethod;
  /** Frames in which this track has been observed (1 = first frame). */
  trackAgeFrames: number;
  /** The track changed side this frame. */
  sideSwitched: boolean;
  /** This frame's evidence cost per side (lower = more likely); diagnostics. */
  sideCost?: Record<HandSide, number>;
};

export type RawHand = {
  /** Anatomical side of the subject. Resolved inside the tracking layer (temporally stable). */
  side: HandSide;
  keypoints: Record<HandKeypointName, RawKeypoint>;
  /** 1 = detected (the provider only returns hands above its presence threshold). */
  score: number;
  detection: HandDetection;
  quality: HandQuality;
  track: HandTrackInfo;
};

/** Why the detected body was / was not trusted as hand-side evidence. */
export type BodyPlausibilityReason =
  | "ok"
  | "noBody"
  | "shouldersNotVisible"
  | "bodyTooSmall"
  | "shouldersInsideHand"
  | "handTooLargeForBody";

export type BodyPlausibility = {
  plausible: boolean;
  reason: BodyPlausibilityReason;
  /** Shoulder width in the image (fraction of image height), when measured. */
  shoulderWidth: number | null;
};

/** Per-frame hand de-duplication / side-assignment diagnostics (DERIVED). */
export type HandAssignmentDiagnostics = {
  /** Hands returned by the provider before de-duplication. */
  detections: number;
  /** Detections removed as duplicates of another (same physical hand). */
  duplicatesRemoved: number;
  /** Pairs overlapping in the image but kept as two different hands (e.g. palms together). */
  overlappingKept: number;
  /** Whether body proximity was used as side evidence this frame, and why. */
  body: BodyPlausibility;
};

/** Measured cost of one tracking step (diagnostics only). */
export type TrackingStepDiagnostics = {
  /** Time to capture the shared input image (0 when the live element is used). */
  captureMs: number;
  poseMs: number;
  handMs: number;
  totalMs: number;
  /** Pose and hands were run on the SAME immutable captured image. */
  sharedImage: boolean;
  /** Version of the hand-side rules of the RUNNING tracker instance (detects stale dev reloads). */
  sideLogicVersion?: number;
};

/** Identity of one tracking step, assigned by the runtime. */
export type FrameContext = {
  /** Capture time of the source video frame, ms (monotonic clock). */
  timestamp: number;
  /** 0, 1, 2, … within a session. */
  frameIndex: number;
  /** Changes whenever tracking (re)starts; temporal state never crosses it. */
  sessionId: string;
};

/**
 * Tracker output after provider-specific conversion, before normalization /
 * smoothing. Contains no provider types; unfiltered and possibly noisy.
 */
export type RawTrackingFrame = FrameContext & {
  image: { width: number; height: number };
  body: RawBody | null;
  /** At most one hand per side. */
  hands: RawHand[];
  diagnostics?: TrackingStepDiagnostics;
  handAssignment?: HandAssignmentDiagnostics;
};
