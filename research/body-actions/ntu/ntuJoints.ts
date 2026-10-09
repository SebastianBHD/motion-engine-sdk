/**
 * NTU RGB+D (Kinect v2) source skeleton — the ONE authoritative joint specification
 * for the NTU parser, body selector and adapter. Nothing else uses Kinect indices.
 *
 * Order = Kinect v2 `JointType` (0-based). NTU documentation numbers joints 1-based
 * (index + 1), as used in `NTU_KINECT_V2_SOURCE_JOINTS` (canonicalBodySpec.ts).
 * Verified on the full NTU RGB+D 60 set (research/body-actions/docs/ntu-investigation-report.md §6.2):
 * anatomically plausible, left/right-symmetric median bone lengths along this tree.
 */

export const NTU_JOINTS = [
  "SpineBase", // 0
  "SpineMid", // 1
  "Neck", // 2
  "Head", // 3
  "ShoulderLeft", // 4
  "ElbowLeft", // 5
  "WristLeft", // 6
  "HandLeft", // 7
  "ShoulderRight", // 8
  "ElbowRight", // 9
  "WristRight", // 10
  "HandRight", // 11
  "HipLeft", // 12
  "KneeLeft", // 13
  "AnkleLeft", // 14
  "FootLeft", // 15
  "HipRight", // 16
  "KneeRight", // 17
  "AnkleRight", // 18
  "FootRight", // 19
  "SpineShoulder", // 20
  "HandTipLeft", // 21
  "ThumbLeft", // 22
  "HandTipRight", // 23
  "ThumbRight", // 24
] as const;

export type NtuJointName = (typeof NTU_JOINTS)[number];

export const NTU_JOINT_COUNT = 25;

/** Explicit indices (never derived from object iteration). Left/Right = the performer's ANATOMICAL side. */
export const NTU_JOINT = {
  SpineBase: 0,
  SpineMid: 1,
  Neck: 2,
  Head: 3,
  ShoulderLeft: 4,
  ElbowLeft: 5,
  WristLeft: 6,
  HandLeft: 7,
  ShoulderRight: 8,
  ElbowRight: 9,
  WristRight: 10,
  HandRight: 11,
  HipLeft: 12,
  KneeLeft: 13,
  AnkleLeft: 14,
  FootLeft: 15,
  HipRight: 16,
  KneeRight: 17,
  AnkleRight: 18,
  FootRight: 19,
  SpineShoulder: 20,
  HandTipLeft: 21,
  ThumbLeft: 22,
  HandTipRight: 23,
  ThumbRight: 24,
} as const satisfies Record<NtuJointName, number>;

/** Kinect v2 skeleton tree (−1 = root). */
export const NTU_JOINT_PARENTS: readonly number[] = Object.freeze([
  -1, 0, 20, 2, 20, 4, 5, 6, 20, 8, 9, 10, 0, 12, 13, 14, 0, 16, 17, 18, 1, 7, 7, 11, 11,
]);

/** Kinect `TrackingState` of a joint (and of a body record). */
export const NTU_TRACKING_STATE = {
  notTracked: 0,
  inferred: 1,
  tracked: 2,
} as const;

export type NtuTrackingState = (typeof NTU_TRACKING_STATE)[keyof typeof NTU_TRACKING_STATE];

/** Kinect v2 nominal skeleton rate. The files carry no timestamps: time = frame index / 30 s. */
export const NTU_NOMINAL_FRAME_RATE_HZ = 30;
