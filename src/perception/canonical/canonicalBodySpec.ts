/**
 * CanonicalBody V1 — the source-independent body skeleton every ML body input
 * is expressed in (BODY_SCHEMA_VERSION 1). Runtime (MediaPipe) and future
 * dataset adapters (NTU RGB+D) both produce exactly these 15 joints.
 *
 * ORDER IS THE CONTRACT: index i in every tensor is CANONICAL_BODY_JOINTS[i].
 *
 *   pelvis
 *   ├── leftHip ── leftKnee ── leftAnkle
 *   ├── rightHip ── rightKnee ── rightAnkle
 *   └── shoulderCenter
 *       ├── head
 *       ├── leftShoulder ── leftElbow ── leftWrist
 *       └── rightShoulder ── rightElbow ── rightWrist
 *
 * Derived joints (identical definition for every source, so sources agree):
 *   pelvis         = (leftHip + rightHip) / 2           valid iff both hips valid
 *   shoulderCenter = (leftShoulder + rightShoulder) / 2 valid iff both shoulders valid
 * Head (source-specific definition, a known approximation):
 *   runtime        = (leftEar + rightEar) / 2           valid iff both ears valid
 *   NTU (future)   = Kinect "Head" joint                 — roughly the same point (head centre)
 *
 * Fine finger state is NOT part of the body: it lives in CanonicalHand.
 */

export const CANONICAL_BODY_JOINTS = [
  "pelvis",
  "shoulderCenter",
  "head",
  "leftShoulder",
  "leftElbow",
  "leftWrist",
  "rightShoulder",
  "rightElbow",
  "rightWrist",
  "leftHip",
  "leftKnee",
  "leftAnkle",
  "rightHip",
  "rightKnee",
  "rightAnkle",
] as const;

export type CanonicalBodyJoint = (typeof CANONICAL_BODY_JOINTS)[number];

export const CANONICAL_BODY_JOINT_COUNT = 15;

/** Explicit indices (never derived from object iteration). */
export const BODY_JOINT_INDEX = {
  pelvis: 0,
  shoulderCenter: 1,
  head: 2,
  leftShoulder: 3,
  leftElbow: 4,
  leftWrist: 5,
  rightShoulder: 6,
  rightElbow: 7,
  rightWrist: 8,
  leftHip: 9,
  leftKnee: 10,
  leftAnkle: 11,
  rightHip: 12,
  rightKnee: 13,
  rightAnkle: 14,
} as const satisfies Record<CanonicalBodyJoint, number>;

/** Parent index per joint (−1 = graph root). Useful for bone vectors / graph models. */
export const CANONICAL_BODY_PARENTS: readonly number[] = Object.freeze([
  -1, // pelvis
  0, // shoulderCenter ← pelvis
  1, // head ← shoulderCenter
  1, // leftShoulder ← shoulderCenter
  3, // leftElbow
  4, // leftWrist
  1, // rightShoulder ← shoulderCenter
  6, // rightElbow
  7, // rightWrist
  0, // leftHip ← pelvis
  9, // leftKnee
  10, // leftAnkle
  0, // rightHip ← pelvis
  12, // rightKnee
  13, // rightAnkle
]);

/**
 * Reference for the FUTURE NTU adapter (not implemented; not validated on real NTU
 * samples yet). Kinect v2 joint numbers are 1-based as in the NTU .skeleton files.
 * Derived joints must be recomputed from hips/shoulders (not SpineBase/SpineShoulder)
 * so both sources share the same definition. Coordinate conversion into canonical
 * axes (expected ≈ (−x, y, −z) for Kinect camera space) is the adapter's job and
 * MUST be verified on real samples first. Tracking states → `valid`/`confidence`
 * are an adapter policy (e.g. TRACKED→valid, INFERRED→valid or invalid per
 * experiment, NOT_TRACKED→invalid); the canonical schema does not change.
 */
export const NTU_KINECT_V2_SOURCE_JOINTS: Readonly<Record<CanonicalBodyJoint, string>> = Object.freeze({
  pelvis: "mean(HipLeft 13, HipRight 17)",
  shoulderCenter: "mean(ShoulderLeft 5, ShoulderRight 9)",
  head: "Head 4",
  leftShoulder: "ShoulderLeft 5",
  leftElbow: "ElbowLeft 6",
  leftWrist: "WristLeft 7",
  rightShoulder: "ShoulderRight 9",
  rightElbow: "ElbowRight 10",
  rightWrist: "WristRight 11",
  leftHip: "HipLeft 13",
  leftKnee: "KneeLeft 14",
  leftAnkle: "AnkleLeft 15",
  rightHip: "HipRight 17",
  rightKnee: "KneeRight 18",
  rightAnkle: "AnkleRight 19",
});
