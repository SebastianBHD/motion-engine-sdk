/**
 * Humanoid bone → node name in a Mixamo-rigged GLTF (e.g. three.js "X Bot").
 * The only file that knows Mixamo naming. GLTF loaders strip ":" from node
 * names, so both spellings are tried by the adapter. Some exporters (e.g. Ready
 * Player Me) use the same names without the "mixamorig:" prefix.
 */
import type { HumanoidBoneName, HumanoidEndpointName } from "./HumanoidRig";

const side = (s: "left" | "right") => (s === "left" ? "Left" : "Right");

function sideBones(s: "left" | "right", p: string): Partial<Record<HumanoidBoneName, string>> {
  const S = side(s);
  return {
    [`${s}Shoulder`]: `${p}${S}Shoulder`,
    [`${s}UpperArm`]: `${p}${S}Arm`,
    [`${s}LowerArm`]: `${p}${S}ForeArm`,
    [`${s}Hand`]: `${p}${S}Hand`,
    [`${s}UpperLeg`]: `${p}${S}UpLeg`,
    [`${s}LowerLeg`]: `${p}${S}Leg`,
    [`${s}Foot`]: `${p}${S}Foot`,
    [`${s}Toes`]: `${p}${S}ToeBase`,
    [`${s}ThumbMetacarpal`]: `${p}${S}HandThumb1`,
    [`${s}ThumbProximal`]: `${p}${S}HandThumb2`,
    [`${s}ThumbDistal`]: `${p}${S}HandThumb3`,
    [`${s}IndexProximal`]: `${p}${S}HandIndex1`,
    [`${s}IndexIntermediate`]: `${p}${S}HandIndex2`,
    [`${s}IndexDistal`]: `${p}${S}HandIndex3`,
    [`${s}MiddleProximal`]: `${p}${S}HandMiddle1`,
    [`${s}MiddleIntermediate`]: `${p}${S}HandMiddle2`,
    [`${s}MiddleDistal`]: `${p}${S}HandMiddle3`,
    [`${s}RingProximal`]: `${p}${S}HandRing1`,
    [`${s}RingIntermediate`]: `${p}${S}HandRing2`,
    [`${s}RingDistal`]: `${p}${S}HandRing3`,
    [`${s}PinkyProximal`]: `${p}${S}HandPinky1`,
    [`${s}PinkyIntermediate`]: `${p}${S}HandPinky2`,
    [`${s}PinkyDistal`]: `${p}${S}HandPinky3`,
  } as Partial<Record<HumanoidBoneName, string>>;
}

export function mixamoBoneMap(prefix = "mixamorig:"): Partial<Record<HumanoidBoneName, string>> {
  return {
    hips: `${prefix}Hips`,
    spine: `${prefix}Spine`,
    chest: `${prefix}Spine1`,
    upperChest: `${prefix}Spine2`,
    neck: `${prefix}Neck`,
    head: `${prefix}Head`,
    ...sideBones("left", prefix),
    ...sideBones("right", prefix),
  };
}

export function mixamoEndpointMap(prefix = "mixamorig:"): Partial<Record<HumanoidEndpointName, string>> {
  return Object.fromEntries(
    (["left", "right"] as const).flatMap((s) =>
      (["Thumb", "Index", "Middle", "Ring", "Pinky"] as const).map((f) => [`${s}${f}Tip`, `${prefix}${side(s)}Hand${f}4`]),
    ),
  );
}

export const MIXAMO_BONE_MAP = mixamoBoneMap();
export const MIXAMO_ENDPOINT_MAP = mixamoEndpointMap();
