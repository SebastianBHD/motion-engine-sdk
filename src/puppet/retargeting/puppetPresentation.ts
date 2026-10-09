/**
 * Puppet-side PRESENTATION of a MotionFrame before retargeting.
 *
 * The MotionFrame itself is never modified (the ML side must keep seeing real
 * measurements). This module derives the frame the puppet should follow:
 *
 *  1. TrackingMode — which body parts are imitated:
 *       fullBody  everything
 *       upperBody torso, head, arms, hands; hips/legs stand still, no root motion
 *       handsOnly only the hands' orientation and fingers; the body holds a fixed
 *                 presentation pose in which the forearm of each OBSERVED hand is
 *                 raised in front, so the hands are clearly visible (an unobserved
 *                 side hangs naturally)
 *  2. Neutral fill — a limb segment the tracker cannot see eases toward a
 *     NATURAL neutral direction (arms hanging, legs straight) instead of the
 *     rig's rest pose, which for most rigs is a T-pose.
 *
 * Pure, deterministic, tracker- and renderer-independent.
 */
import type { Vec3 } from "@/math/types";
import { add, lerp, length, normalize, scale, sub } from "@/math/vec3";
import { smoothstep } from "@/math/scalar";
import { createNeutralBodyPose } from "@/motion/neutral";
import { mapHandJoints } from "@/motion/topology";
import { BODY_JOINT_NAMES, type BodyJointName, type BodyPose, type HandPose, type MotionFrame } from "@/motion/types";
import type { TrackingMode } from "@/motion/trackingMode";

const NEUTRAL = createNeutralBodyPose();

const LEG_JOINTS: BodyJointName[] = [
  "leftHip", "leftKnee", "leftAnkle", "leftHeel", "leftToe",
  "rightHip", "rightKnee", "rightAnkle", "rightHeel", "rightToe",
];

/** Chains whose segments fall back to neutral directions when unseen. */
const LIMB_CHAINS: BodyJointName[][] = [
  ["leftShoulder", "leftElbow", "leftWrist"],
  ["rightShoulder", "rightElbow", "rightWrist"],
  ["leftHip", "leftKnee", "leftAnkle", "leftToe"],
  ["rightHip", "rightKnee", "rightAnkle", "rightToe"],
];

/** Segment confidence below/above which the neutral/real direction is used. */
const FILL_LOW = 0.3;
const FILL_HIGH = 0.7;

function cloneBody(body: BodyPose): BodyPose {
  const out = {} as BodyPose;
  for (const n of BODY_JOINT_NAMES) out[n] = { position: { ...body[n].position }, confidence: body[n].confidence };
  return out;
}

/**
 * Re-expresses each limb chain from its root joint, blending every segment's
 * direction between the neutral pose (unseen) and the measurement (seen).
 * Filled segments get full confidence: the puppet should follow them.
 */
export function fillUnobservedLimbs(body: BodyPose): BodyPose {
  const out = cloneBody(body);
  for (const chain of LIMB_CHAINS) {
    for (let i = 1; i < chain.length; i++) {
      const parent = chain[i - 1];
      const child = chain[i];
      const neutralVec = sub(NEUTRAL[child].position, NEUTRAL[parent].position);
      const neutralDir = normalize(neutralVec)!;
      const realDir = normalize(sub(body[child].position, body[parent].position));
      const w = realDir ? smoothstep(FILL_LOW, FILL_HIGH, Math.min(body[parent].confidence, body[child].confidence)) : 0;
      if (w >= 1) continue; // fully observed: keep the measurement untouched
      const dir = normalize(lerp(neutralDir, realDir ?? neutralDir, w)) ?? neutralDir;
      out[child] = { position: add(out[parent].position, scale(dir, length(neutralVec))), confidence: 1 };
    }
  }
  return out;
}

/** Fixed pose for hand focus: forearm raised in front of the body, elbow bent ~90°. */
function presentArm(body: BodyPose, side: "left" | "right"): void {
  const s = side === "left" ? 1 : -1;
  const shoulder = NEUTRAL[`${side}Shoulder`].position;
  const elbow: Vec3 = { x: shoulder.x + s * 0.03, y: shoulder.y - 0.27, z: 0.06 };
  const wrist: Vec3 = { x: elbow.x - s * 0.05, y: elbow.y + 0.1, z: elbow.z + 0.24 };
  body[`${side}Shoulder`] = { position: { ...shoulder }, confidence: 1 };
  body[`${side}Elbow`] = { position: elbow, confidence: 1 };
  body[`${side}Wrist`] = { position: wrist, confidence: 1 };
}

/** Same hand shape and orientation, translated so its wrist sits at `wrist`. */
function moveHandTo(hand: HandPose, wrist: Vec3): HandPose {
  const offset = sub(wrist, hand.wrist.position);
  return mapHandJoints(hand, (j) => ({ position: add(j.position, offset), confidence: j.confidence }));
}

/** Derives the frame the puppet should follow for a given tracking mode. */
export function presentFrameForPuppet(frame: MotionFrame, mode: TrackingMode): MotionFrame {
  let body = cloneBody(frame.body);
  let leftHand = frame.leftHand;
  let rightHand = frame.rightHand;
  let root = frame.root;

  if (mode === "upperBody") {
    for (const n of LEG_JOINTS) body[n] = { position: { ...NEUTRAL[n].position }, confidence: 0 };
    root = { position: { ...root.position }, confidence: 0 };
  }

  if (mode === "handsOnly") {
    // Whole body frozen in the neutral pose. It is a fully specified pose the
    // puppet must hold, so every joint gets full confidence.
    body = createNeutralBodyPose();
    for (const n of BODY_JOINT_NAMES) body[n].confidence = 1;
    if (frame.leftHand) presentArm(body, "left");
    if (frame.rightHand) presentArm(body, "right");
    leftHand = frame.leftHand ? moveHandTo(frame.leftHand, body.leftWrist.position) : null;
    rightHand = frame.rightHand ? moveHandTo(frame.rightHand, body.rightWrist.position) : null;
    root = { position: { ...root.position }, confidence: 0 };
  }

  return { ...frame, root, body: fillUnobservedLimbs(body), leftHand, rightHand };
}
