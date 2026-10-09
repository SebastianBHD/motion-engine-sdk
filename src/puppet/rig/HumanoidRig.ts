/**
 * Renderer-independent humanoid rig abstraction.
 *
 * The retargeter speaks ONLY this vocabulary. A concrete character (GLTF,
 * procedural, VRM…) provides an adapter that
 *  1. reports its rest pose in CANONICAL space (model faces +Z, its left is +X,
 *     +Y up, meters — see motion/canonicalCoordinates.ts), and
 *  2. applies a RigPose to its real bones.
 * Replacing the mannequin = writing a new adapter / bone map.
 */
import type { Quat, Vec3 } from "@/math/types";

const SIDES = ["left", "right"] as const;
export type Side = (typeof SIDES)[number];

export const AXIAL_BONES = ["hips", "spine", "chest", "upperChest", "neck", "head"] as const;

const LIMB_BONE_SUFFIXES = [
  "Shoulder",
  "UpperArm",
  "LowerArm",
  "Hand",
  "UpperLeg",
  "LowerLeg",
  "Foot",
  "Toes",
] as const;

export const FINGER_BONE_SUFFIXES = [
  "ThumbMetacarpal",
  "ThumbProximal",
  "ThumbDistal",
  "IndexProximal",
  "IndexIntermediate",
  "IndexDistal",
  "MiddleProximal",
  "MiddleIntermediate",
  "MiddleDistal",
  "RingProximal",
  "RingIntermediate",
  "RingDistal",
  "PinkyProximal",
  "PinkyIntermediate",
  "PinkyDistal",
] as const;

type LimbBone = `${Side}${(typeof LIMB_BONE_SUFFIXES)[number]}`;
type FingerBone = `${Side}${(typeof FINGER_BONE_SUFFIXES)[number]}`;

export type HumanoidBoneName = (typeof AXIAL_BONES)[number] | LimbBone | FingerBone;

export const HUMANOID_BONE_NAMES: HumanoidBoneName[] = [
  ...AXIAL_BONES,
  ...SIDES.flatMap((s) => LIMB_BONE_SUFFIXES.map((b) => `${s}${b}` as LimbBone)),
  ...SIDES.flatMap((s) => FINGER_BONE_SUFFIXES.map((b) => `${s}${b}` as FingerBone)),
];

/** Bones without which the retargeter cannot run. */
export const REQUIRED_BONES: HumanoidBoneName[] = [
  "hips",
  "spine",
  "neck",
  "head",
  ...SIDES.flatMap((s) =>
    (["UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot"] as const).map((b) => `${s}${b}` as LimbBone),
  ),
];

/** Non-rotating end points (finger tips) used to measure the rest direction of the last segment. */
export type HumanoidEndpointName = `${Side}${"Thumb" | "Index" | "Middle" | "Ring" | "Pinky"}Tip`;

export type RigBoneRest = {
  /** Nearest humanoid ancestor, or null for the root (hips). */
  parent: HumanoidBoneName | null;
  /** Rest rotation relative to the humanoid parent's frame. */
  restLocal: Quat;
  /** Rest rotation in canonical model space. */
  restWorld: Quat;
  /** Rest joint position in canonical model space (meters). */
  restPosition: Vec3;
};

export type HumanoidRigDescription = {
  bones: Partial<Record<HumanoidBoneName, RigBoneRest>>;
  endpoints: Partial<Record<HumanoidEndpointName, Vec3>>;
};

/** Output of retargeting: local rotations relative to the humanoid parent + root offset. */
export type RigPose = {
  rotations: Partial<Record<HumanoidBoneName, Quat>>;
  /** Hips translation from rest, canonical meters. */
  hipsOffset: Vec3;
};

export interface HumanoidRig {
  readonly description: HumanoidRigDescription;
  applyPose(pose: RigPose): void;
  resetToRest(): void;
}

export function missingRequiredBones(description: HumanoidRigDescription): HumanoidBoneName[] {
  return REQUIRED_BONES.filter((b) => !description.bones[b]);
}
