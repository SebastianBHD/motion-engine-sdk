/**
 * Builds the HumanoidRig for a loaded character, according to its rig
 * convention. The only place that chooses between bone-map strategies.
 */
import type { Object3D } from "three";
import type { GLTF } from "three/examples/jsm/loaders/GLTFLoader.js";
import { GLTFHumanoidRigAdapter } from "../rig/GLTFHumanoidRigAdapter";
import type { HumanoidBoneName } from "../rig/HumanoidRig";
import { mixamoBoneMap, mixamoEndpointMap } from "../rig/mixamoBoneMap";
import { readVrmRig } from "../rig/vrmBoneMap";
import type { CharacterDefinition } from "./characters";

export function createCharacterRig(character: CharacterDefinition, gltf: GLTF): GLTFHumanoidRigAdapter {
  const { rig } = character;
  if (rig.kind === "mixamo") {
    return new GLTFHumanoidRigAdapter(gltf.scene, {
      boneMap: mixamoBoneMap(rig.prefix),
      endpointMap: mixamoEndpointMap(rig.prefix),
    });
  }

  const vrm = readVrmRig(gltf.parser.json);
  if (!vrm) throw new Error(`${character.name}: file has no VRM humanoid definition`);
  // Resolve glTF node indices to the scene-graph objects the loader created.
  const byIndex = new Map<number, Object3D>();
  gltf.scene.traverse((o) => {
    const index = gltf.parser.associations.get(o)?.nodes;
    if (index !== undefined && !byIndex.has(index)) byIndex.set(index, o);
  });
  const boneMap: Partial<Record<HumanoidBoneName, Object3D>> = {};
  for (const [bone, index] of Object.entries(vrm.nodes) as [HumanoidBoneName, number][]) {
    const node = byIndex.get(index);
    if (node) boneMap[bone] = node;
  }
  return new GLTFHumanoidRigAdapter(gltf.scene, { boneMap, modelToCanonical: vrm.modelToCanonical });
}
