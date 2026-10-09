/** Canonical MotionFrame fixtures (no tracker involved). */
import type { Vec3 } from "@/math/types";
import { fromAxisAngle, rotate } from "@/math/quat";
import { add, scale, UNIT_Z } from "@/math/vec3";
import { createNeutralBodyPose } from "@/motion/neutral";
import {
  BODY_JOINT_NAMES,
  MOTION_FRAME_SCHEMA_VERSION,
  type BodyJointName,
  type BodyPose,
  type FingerName,
  type HandPose,
  type Joint,
  type MotionFrame,
} from "@/motion/types";

/** Neutral standing body, fully confident, with overrides. */
export function body(overrides: Partial<Record<BodyJointName, Vec3>> = {}, confidence = 1): BodyPose {
  const b = createNeutralBodyPose();
  for (const name of BODY_JOINT_NAMES) {
    b[name] = { position: overrides[name] ?? b[name].position, confidence };
  }
  return b;
}

/** Arms straight out to the sides (T-pose), matching a T-pose rig's rest. */
export const T_POSE_ARMS: Partial<Record<BodyJointName, Vec3>> = {
  leftShoulder: { x: 0.18, y: 0.5, z: 0 },
  leftElbow: { x: 0.46, y: 0.5, z: 0 },
  leftWrist: { x: 0.74, y: 0.5, z: 0 },
  leftIndexKnuckle: { x: 0.83, y: 0.5, z: 0.02 },
  leftPinkyKnuckle: { x: 0.82, y: 0.5, z: -0.03 },
  rightShoulder: { x: -0.18, y: 0.5, z: 0 },
  rightElbow: { x: -0.46, y: 0.5, z: 0 },
  rightWrist: { x: -0.74, y: 0.5, z: 0 },
  rightIndexKnuckle: { x: -0.83, y: 0.5, z: 0.02 },
  rightPinkyKnuckle: { x: -0.82, y: 0.5, z: -0.03 },
};

const J = (position: Vec3): Joint => ({ position, confidence: 1 });

/**
 * LEFT hand in the T-pose, palm facing down, fingers pointing +X, thumb
 * toward +Z. `curl` gives each finger's flexion per joint (radians); flexion
 * bends toward the palm (−Y).
 */
export function leftHandTPose(wrist: Vec3, curl: Partial<Record<FingerName, number>> = {}): HandPose {
  const bases: Record<Exclude<FingerName, "thumb">, number> = { index: 0.024, middle: 0.004, ring: -0.016, pinky: -0.034 };
  const segs = [0.045, 0.028, 0.024];
  const flex = (dir: Vec3, angle: number) => rotate(fromAxisAngle(UNIT_Z, -angle), dir);
  const finger = (name: Exclude<FingerName, "thumb">) => {
    const a = curl[name] ?? 0;
    const mcp = add(wrist, { x: 0.09, y: 0, z: bases[name] });
    let dir: Vec3 = { x: 1, y: 0, z: 0 };
    const pts = [mcp];
    for (const len of segs) {
      dir = flex(dir, a);
      pts.push(add(pts[pts.length - 1], scale(dir, len)));
    }
    return { mcp: J(pts[0]), pip: J(pts[1]), dip: J(pts[2]), tip: J(pts[3]) };
  };
  // Thumb: from the palm toward +X+Z; curling folds it across the palm (−Z, −Y).
  const tc = curl.thumb ?? 0;
  const cmc = add(wrist, { x: 0.025, y: -0.01, z: 0.025 });
  let tdir: Vec3 = { x: 0.6, y: -0.2, z: 0.77 };
  const tpts = [cmc];
  for (const len of [0.04, 0.032, 0.027]) {
    tdir = rotate(fromAxisAngle({ x: 0, y: 1, z: 0 }, -tc), tdir);
    tpts.push(add(tpts[tpts.length - 1], scale(tdir, len)));
  }
  return {
    wrist: J(wrist),
    thumb: { cmc: J(tpts[0]), mcp: J(tpts[1]), ip: J(tpts[2]), tip: J(tpts[3]) },
    index: finger("index"),
    middle: finger("middle"),
    ring: finger("ring"),
    pinky: finger("pinky"),
    confidence: 1,
  };
}

export function frame(parts: Partial<MotionFrame> & { body: BodyPose }, timestamp = 0): MotionFrame {
  return {
    schemaVersion: MOTION_FRAME_SCHEMA_VERSION,
    timestamp,
    root: { position: { x: 0, y: 0, z: -2 }, confidence: 1 },
    leftHand: null,
    rightHand: null,
    tracking: {
      state: "tracking",
      bodyConfidence: 1,
      leftHandConfidence: parts.leftHand ? 1 : 0,
      rightHandConfidence: parts.rightHand ? 1 : 0,
      bodyAgeMs: 0,
      leftHandAgeMs: parts.leftHand ? 0 : -1,
      rightHandAgeMs: parts.rightHand ? 0 : -1,
    },
    ...parts,
  };
}
