/**
 * Humanoid bone → glTF node index for VRM avatars, read from the file itself.
 *
 * VRM standardizes the humanoid skeleton (including fingers) in a glTF
 * extension, so no per-model naming table is needed:
 *   - VRM 1.0: extensions.VRMC_vrm.humanoid.humanBones = { hips: { node }, … }
 *   - VRM 0.x: extensions.VRM.humanoid.humanBones = [{ bone: "hips", node }, …]
 * VRM names match ours except "Little" (VRM) = "Pinky" (ours).
 *
 * VRM 1.0 models face +Z (our canonical forward); VRM 0.x models face −Z and
 * need a 180° turn about +Y.
 */
import type { Quat } from "@/math/types";
import { HUMANOID_BONE_NAMES, type HumanoidBoneName } from "./HumanoidRig";

type GLTFJson = {
  extensions?: {
    VRMC_vrm?: { humanoid?: { humanBones?: Record<string, { node: number }> } };
    VRM?: { humanoid?: { humanBones?: Array<{ bone: string; node: number }> } };
  };
};

export type VrmRigInfo = {
  version: "1.0" | "0.x";
  /** Humanoid bone → glTF node index. */
  nodes: Partial<Record<HumanoidBoneName, number>>;
  modelToCanonical: Quat;
};

const KNOWN = new Set<string>(HUMANOID_BONE_NAMES);
const toOurName = (vrmName: string) => vrmName.replace("Little", "Pinky");

export function readVrmRig(json: GLTFJson): VrmRigInfo | null {
  const entries: Array<[string, number]> = [];
  let version: VrmRigInfo["version"];
  const v1 = json.extensions?.VRMC_vrm?.humanoid?.humanBones;
  const v0 = json.extensions?.VRM?.humanoid?.humanBones;
  if (v1) {
    version = "1.0";
    for (const [name, bone] of Object.entries(v1)) entries.push([name, bone.node]);
  } else if (v0) {
    version = "0.x";
    for (const bone of v0) entries.push([bone.bone, bone.node]);
  } else {
    return null;
  }

  const nodes: Partial<Record<HumanoidBoneName, number>> = {};
  for (const [vrmName, node] of entries) {
    const name = toOurName(vrmName);
    if (KNOWN.has(name) && Number.isInteger(node)) nodes[name as HumanoidBoneName] = node;
  }
  const modelToCanonical: Quat = version === "1.0" ? { x: 0, y: 0, z: 0, w: 1 } : { x: 0, y: 1, z: 0, w: 0 };
  return { version, nodes, modelToCanonical };
}
