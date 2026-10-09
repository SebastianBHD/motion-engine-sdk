/**
 * Placeholder poses used ONLY where nothing has been observed yet. Every joint
 * produced here has confidence 0, so consumers (retargeting, ML) know it is not
 * a measurement. Canonical axes, pelvis origin, meters; relaxed standing pose.
 */
import type { BodyJointName, BodyPose, HandPose, HandSide, Joint } from "./types";
import { BODY_JOINT_NAMES } from "./types";
import type { Vec3 } from "@/math/types";

const NEUTRAL_BODY_POSITIONS: Record<BodyJointName, Vec3> = {
  pelvis: { x: 0, y: 0, z: 0 },
  spine: { x: 0, y: 0.17, z: 0 },
  chest: { x: 0, y: 0.34, z: 0 },
  neck: { x: 0, y: 0.5, z: 0 },
  head: { x: 0, y: 0.66, z: 0 },
  nose: { x: 0, y: 0.64, z: 0.1 },
  leftEye: { x: 0.03, y: 0.67, z: 0.08 },
  rightEye: { x: -0.03, y: 0.67, z: 0.08 },
  leftEar: { x: 0.075, y: 0.66, z: 0 },
  rightEar: { x: -0.075, y: 0.66, z: 0 },
  leftShoulder: { x: 0.18, y: 0.5, z: 0 },
  leftElbow: { x: 0.22, y: 0.22, z: 0 },
  leftWrist: { x: 0.24, y: -0.03, z: 0.02 },
  rightShoulder: { x: -0.18, y: 0.5, z: 0 },
  rightElbow: { x: -0.22, y: 0.22, z: 0 },
  rightWrist: { x: -0.24, y: -0.03, z: 0.02 },
  leftIndexKnuckle: { x: 0.25, y: -0.12, z: 0.04 },
  leftPinkyKnuckle: { x: 0.25, y: -0.11, z: -0.01 },
  leftThumbKnuckle: { x: 0.24, y: -0.08, z: 0.05 },
  rightIndexKnuckle: { x: -0.25, y: -0.12, z: 0.04 },
  rightPinkyKnuckle: { x: -0.25, y: -0.11, z: -0.01 },
  rightThumbKnuckle: { x: -0.24, y: -0.08, z: 0.05 },
  leftHip: { x: 0.09, y: 0, z: 0 },
  leftKnee: { x: 0.1, y: -0.43, z: 0.01 },
  leftAnkle: { x: 0.1, y: -0.85, z: -0.01 },
  leftHeel: { x: 0.1, y: -0.9, z: -0.06 },
  leftToe: { x: 0.11, y: -0.93, z: 0.14 },
  rightHip: { x: -0.09, y: 0, z: 0 },
  rightKnee: { x: -0.1, y: -0.43, z: 0.01 },
  rightAnkle: { x: -0.1, y: -0.85, z: -0.01 },
  rightHeel: { x: -0.1, y: -0.9, z: -0.06 },
  rightToe: { x: -0.11, y: -0.93, z: 0.14 },
};

const unobserved = (position: Vec3): Joint => ({ position: { ...position }, confidence: 0 });

export function createNeutralBodyPose(): BodyPose {
  const body = {} as BodyPose;
  for (const name of BODY_JOINT_NAMES) body[name] = unobserved(NEUTRAL_BODY_POSITIONS[name]);
  return body;
}

/** Relaxed open hand hanging down at the side of the neutral body. */
export function createNeutralHandPose(side: HandSide): HandPose {
  const s = side === "left" ? 1 : -1;
  const w = NEUTRAL_BODY_POSITIONS[side === "left" ? "leftWrist" : "rightWrist"];
  const at = (dx: number, dy: number, dz: number): Joint => unobserved({ x: w.x + s * dx, y: w.y + dy, z: w.z + dz });
  const finger = (dz: number) => ({
    mcp: at(0.005, -0.09, dz),
    pip: at(0.007, -0.13, dz),
    dip: at(0.008, -0.155, dz),
    tip: at(0.009, -0.175, dz),
  });
  return {
    wrist: at(0, 0, 0),
    thumb: { cmc: at(0, -0.02, 0.025), mcp: at(-0.005, -0.05, 0.045), ip: at(-0.008, -0.08, 0.055), tip: at(-0.01, -0.1, 0.06) },
    index: finger(0.03),
    middle: finger(0.01),
    ring: finger(-0.01),
    pinky: finger(-0.03),
    confidence: 0,
  };
}
