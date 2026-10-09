/**
 * EVERY numeric constant of the ML preprocessing, in one place (PREPROCESSING_VERSION 1).
 * Changing any value changes model inputs → bump PREPROCESSING_VERSION (see versions.ts).
 * A Python port must use exactly these values (they are also written into every
 * parity fixture under tests/fixtures/preprocessing-v1).
 *
 * Units: canonical meters, milliseconds, radians.
 */

/** Canonical temporal grid (see temporal/grid.ts). NTU skeletons are natively ~30 Hz. */
export const CANONICAL_RATE_HZ = 30;

/**
 * Two VALID source samples may be linearly interpolated only if they are at most
 * this far apart. Runtime processing runs at ~15–30 Hz (33–67 ms between samples);
 * 150 ms bridges one dropped step at 15 Hz or two at ~25 Hz, and never a real
 * occlusion. Gap test is inclusive: (t1 − t0) ≤ MAX_INTERPOLATION_GAP_MS.
 */
export const MAX_INTERPOLATION_GAP_MS = 150;

export const BODY_NORMALIZATION = {
  /**
   * 3D shoulder width (m) accepted as a scale sample. Real adults measure ≈0.30–0.40 m in both
   * MediaPipe world landmarks and Kinect skeletons; values outside this are tracker failures.
   */
  MIN_SHOULDER_WIDTH_M: 0.15,
  MAX_SHOULDER_WIDTH_M: 0.7,
  /** A window is usable only if at least this fraction of its timesteps has a valid scale sample. */
  MIN_SCALE_SAMPLE_FRACTION: 0.5,
  /**
   * Yaw is estimated only if |mean shoulder vector projected on XZ| ≥ this × scale.
   * Otherwise the shoulder line is (near) vertical — yaw is undefined and 0 is used.
   */
  MIN_YAW_HORIZONTAL_RATIO: 0.2,
  /** Minimum number of valid root samples in a window to emit a root channel (1 sample carries no motion). */
  MIN_ROOT_SAMPLES: 2,
} as const;

export const HAND_NORMALIZATION = {
  /** Absolute guard against division by ~0 (meters). Real palms are ≈0.07–0.10 m. */
  MIN_PALM_SCALE: 1e-6,
  /** |wrist → middle MCP| must be at least this × palm scale to define the palm's long axis. */
  MIN_LONG_AXIS_RATIO: 0.25,
  /** |pinky MCP → index MCP| orthogonal to the long axis must be at least this × palm scale. */
  MIN_SPREAD_RATIO: 0.15,
} as const;

/** Body-joint reliability used by the runtime adapter (same rule as motion/observationValidity). */
export const RUNTIME_BODY_MIN_VISIBILITY = 0.5;

/** Root (pelvis translation) confidence needed for the runtime translation to count as valid. */
export const RUNTIME_ROOT_MIN_CONFIDENCE = 0.5;
