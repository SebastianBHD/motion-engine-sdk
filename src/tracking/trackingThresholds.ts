/**
 * EVERY tunable tracking threshold, in one place.
 *
 * These are conservative engineering defaults, NOT calibrated values: they were
 * chosen from geometry, a few real captures and unit tests. They should be
 * re-tuned from labelled real recordings. Tracker-agnostic (units: normalized
 * image coordinates measured as a fraction of image HEIGHT unless noted;
 * world values in meters).
 */

export const BODY_THRESHOLDS = {
  /** Tracker visibility at/above which a body landmark counts as observed (not a guess). */
  RELIABLE_VISIBILITY: 0.5,
  /** Body wrist visibility needed to anchor a hand's 3D shape to it (MotionNormalizer). */
  HAND_ANCHOR_WRIST_VISIBILITY: 0.3,
} as const;

/** Hand usability checks (tracking/handQuality.ts). */
export const HAND_QUALITY = {
  /** Palm scale (mean wrist→MCP distance, world meters) plausible range. Adult palms ≈ 0.07–0.10 m. */
  MIN_PALM_SCALE_M: 0.02,
  MAX_PALM_SCALE_M: 0.25,
  /** index MCP ↔ pinky MCP distance must be at least this fraction of the palm scale. */
  MIN_PALM_SPREAD_RATIO: 0.15,
  /** No finger segment may be longer than this many palm scales. */
  MAX_SEGMENT_TO_PALM_RATIO: 2.0,
  /** Minimum hand bounding-box diagonal (fraction of image height; ≈ 22 px at 720p). */
  MIN_IMAGE_SIZE: 0.03,
  /** Severely truncated when this many of the 21 landmarks are outside the image (or any palm landmark is). */
  SEVERE_OUTSIDE_COUNT: 5,
} as const;

/** Temporal left/right assignment (tracking/HandSideTracker.ts). */
export const HAND_SIDE_TRACKING = {
  /** A track not observed for longer than this is forgotten (new id, no side memory). */
  TRACK_TIMEOUT_MS: 500,
  /** Max wrist displacement between frames to continue a track. */
  MAX_MATCH_DISTANCE: 0.25,
  /** Added to the matching distance when a detection's evidence prefers the other side (tie-break at contact). */
  MATCH_SIDE_PENALTY: 0.05,
  /** Visibility needed for a body hand point (wrist / knuckle) to count as evidence. */
  RELIABLE_BODY_WRIST_VISIBILITY: BODY_THRESHOLDS.RELIABLE_VISIBILITY,
  /**
   * With only ONE side's body hand visible: body-to-palm distance, relative to
   * radius = max(MIN_BODY_RADIUS, BODY_RADIUS_HAND_FACTOR × hand image size),
   * maps linearly from "that side" (0) to "the other side" (≥ 1).
   */
  BODY_RADIUS_HAND_FACTOR: 0.75,
  MIN_BODY_RADIUS: 0.08,
  BODY_WEIGHT: 1.0,
  /** Classifier weight when it is the only evidence… */
  CLASSIFIER_WEIGHT: 0.5,
  /** …and when (plausible) body evidence exists. */
  CLASSIFIER_WEIGHT_WITH_BODY: 0.2,
  /** Evidence must prefer the other side by at least this much to count against a track. */
  SWITCH_MARGIN: 0.15,
  /** Consecutive contradicting frames required to switch a track's side. */
  SWITCH_FRAMES: 3,
  /** Cost of assigning a tracked hand to the side opposite its track (conflict resolution). */
  TRACK_BREAK_COST: 1.0,
} as const;

/**
 * Gate deciding whether the detected BODY is trustworthy enough to act as
 * hand-side evidence. Pose models hallucinate a full, high-visibility body
 * inside a close-up hand; such bodies are small relative to the hand and sit
 * inside it (measured on real captures: shoulder widths 0.05–0.25 of the image
 * height, both shoulders inside a hand 0.5–0.7 tall).
 */
export const BODY_PLAUSIBILITY = {
  /** Both shoulders must have at least this visibility. */
  SHOULDER_VISIBILITY: BODY_THRESHOLDS.RELIABLE_VISIBILITY,
  /** Minimum shoulder width in the image (a real adult ≥ ~6 m away at 65° HFOV). */
  MIN_SHOULDER_WIDTH: 0.08,
  /** A detected hand may be at most this many shoulder widths large (bbox diagonal). */
  MAX_HAND_TO_SHOULDER_RATIO: 1.5,
} as const;

/**
 * Two detections are a DUPLICATE (same physical hand) only if their image
 * layout AND their 3D (wrist-relative, world) shape are near-identical AND no
 * "two hands" evidence exists:
 *  - two tracks of different sides were just observed at that spot, or
 *  - the provider labels them as opposite hands, both with high confidence.
 * (Flat palms pressed together are nearly mirror-symmetric, so geometry alone
 * cannot separate them from a duplicate.)
 */
export const HAND_DUPLICATES = {
  /**
   * Mean per-landmark image distance / hand image size below which layouts are
   * "identical". Generous on purpose: the 3D-shape test below is what separates
   * a duplicate from two real overlapping hands.
   */
  MAX_IMAGE_MEAN_RATIO: 0.15,
  /** Mean per-landmark wrist-relative world distance / palm scale below which shapes are "identical". */
  MAX_WORLD_MEAN_RATIO: 0.15,
  /** Opposite handedness labels veto a duplicate only if BOTH scores reach this (low-confidence labels are noise). */
  OPPOSITE_LABEL_MIN_SCORE: 0.8,
} as const;

/**
 * Placing each hand in body space from its IMAGE position (MotionNormalizer).
 * The hand model's 2D landmarks are precise, but its 3D output is hand-centred;
 * the body model's 3D wrist is often displaced when the hands are close to the
 * camera/face. The hand is therefore placed at its image position, converted to
 * meters with the shoulders' own meters-per-pixel, perspective-corrected with
 * the wrist depth.
 */
export const HAND_ANCHORING = {
  /** Both shoulders need this visibility to provide the image→meters scale. */
  SHOULDER_VISIBILITY: BODY_THRESHOLDS.RELIABLE_VISIBILITY,
  /** Minimum shoulder width in pixels for a usable scale. */
  MIN_SHOULDER_WIDTH_PX: 20,
  /** Clamp of the perspective factor (depth of shoulders / depth of the hand). */
  MIN_PERSPECTIVE_FACTOR: 0.3,
  MAX_PERSPECTIVE_FACTOR: 1.5,
} as const;
