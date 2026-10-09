import type { Joint } from "./Joint";

/** Long finger joints, proximal → distal: knuckle, middle joint, last joint, fingertip. */
export type FingerPose = {
  mcp: Joint;
  pip: Joint;
  dip: Joint;
  tip: Joint;
};

/**
 * The thumb is anatomically different: its base joint is the carpometacarpal
 * (CMC) joint deep in the palm, then MCP, then a single interphalangeal (IP).
 */
export type ThumbPose = {
  cmc: Joint;
  mcp: Joint;
  ip: Joint;
  tip: Joint;
};

export const FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"] as const;
export type FingerName = (typeof FINGER_NAMES)[number];

export type HandSide = "left" | "right";

/**
 * One hand in the SAME canonical space as `BodyPose` (pelvis-relative meters):
 * the hand's shape comes from the hand tracker and is anchored so that
 * `wrist` coincides with the corresponding body wrist.
 */
export type HandPose = {
  wrist: Joint;
  thumb: ThumbPose;
  index: FingerPose;
  middle: FingerPose;
  ring: FingerPose;
  pinky: FingerPose;
  /** Overall hand presence confidence ∈ [0, 1]. */
  confidence: number;
};
