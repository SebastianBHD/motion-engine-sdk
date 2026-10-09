/**
 * Structural helpers over the motion domain: iterate hand joints in a fixed
 * order, read finger chains generically. Shared by smoothing, retargeting and
 * (later) ML preprocessing so nobody hand-rolls these traversals.
 */
import type { FingerName, HandPose, Joint } from "./types";
import { FINGER_NAMES } from "./types";

/** Four joints of a finger from base to tip, uniform for thumb and fingers. */
export function fingerChain(hand: HandPose, finger: FingerName): [Joint, Joint, Joint, Joint] {
  if (finger === "thumb") return [hand.thumb.cmc, hand.thumb.mcp, hand.thumb.ip, hand.thumb.tip];
  const f = hand[finger];
  return [f.mcp, f.pip, f.dip, f.tip];
}

/** Fixed-order list of all 21 hand joints (wrist, then each finger base → tip). */
export function handJointList(hand: HandPose): Joint[] {
  const out: Joint[] = [hand.wrist];
  for (const finger of FINGER_NAMES) out.push(...fingerChain(hand, finger));
  return out;
}

/** Returns a structurally identical hand with every joint transformed. */
export function mapHandJoints(hand: HandPose, fn: (joint: Joint, index: number) => Joint): HandPose {
  let i = 0;
  const m = (j: Joint) => fn(j, i++);
  const wrist = m(hand.wrist);
  const thumb = { cmc: m(hand.thumb.cmc), mcp: m(hand.thumb.mcp), ip: m(hand.thumb.ip), tip: m(hand.thumb.tip) };
  const finger = (f: HandPose["index"]) => ({ mcp: m(f.mcp), pip: m(f.pip), dip: m(f.dip), tip: m(f.tip) });
  const index = finger(hand.index);
  const middle = finger(hand.middle);
  const ring = finger(hand.ring);
  const pinky = finger(hand.pinky);
  return { wrist, thumb, index, middle, ring, pinky, confidence: hand.confidence };
}

export const HAND_JOINT_COUNT = 21;
