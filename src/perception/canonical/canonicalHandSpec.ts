/**
 * CanonicalHand V1 — 21-point hand topology (HAND_SCHEMA_VERSION 1).
 * Same topology as the common 21-keypoint hand convention; the ORDER below is
 * ours and is the contract (index i in every tensor is CANONICAL_HAND_JOINTS[i]).
 * Source adapters map by NAME — no provider index leaks past an adapter.
 */

export const CANONICAL_HAND_JOINTS = [
  "wrist",
  "thumbCmc",
  "thumbMcp",
  "thumbIp",
  "thumbTip",
  "indexMcp",
  "indexPip",
  "indexDip",
  "indexTip",
  "middleMcp",
  "middlePip",
  "middleDip",
  "middleTip",
  "ringMcp",
  "ringPip",
  "ringDip",
  "ringTip",
  "pinkyMcp",
  "pinkyPip",
  "pinkyDip",
  "pinkyTip",
] as const;

export type CanonicalHandJoint = (typeof CANONICAL_HAND_JOINTS)[number];

export const CANONICAL_HAND_JOINT_COUNT = 21;

export const HAND_JOINT_INDEX = {
  wrist: 0,
  thumbCmc: 1,
  thumbMcp: 2,
  thumbIp: 3,
  thumbTip: 4,
  indexMcp: 5,
  indexPip: 6,
  indexDip: 7,
  indexTip: 8,
  middleMcp: 9,
  middlePip: 10,
  middleDip: 11,
  middleTip: 12,
  ringMcp: 13,
  ringPip: 14,
  ringDip: 15,
  ringTip: 16,
  pinkyMcp: 17,
  pinkyPip: 18,
  pinkyDip: 19,
  pinkyTip: 20,
} as const satisfies Record<CanonicalHandJoint, number>;

/** Parent index per joint (−1 = wrist root). */
export const CANONICAL_HAND_PARENTS: readonly number[] = Object.freeze([
  -1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19,
]);

/** The side every hand is expressed as after canonicalization (left hands are reflected). */
export const CANONICAL_HANDEDNESS = "right" as const;
