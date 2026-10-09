/**
 * HumanoidRig implementation for a skinned GLTF scene graph (three.js).
 *
 * At construction it inspects the model IN ITS REST (bind) POSE and records,
 * per humanoid bone, the rest rotation/position in canonical space. No bone
 * axis convention is assumed anywhere: the retargeter works from measured
 * rest positions, and this adapter converts its canonical local rotations back
 * into each three.js bone's own parent space.
 */
import { Matrix4, Object3D, Quaternion, Vector3 } from "three";
import type { Quat, Vec3 } from "@/math/types";
import {
  HUMANOID_BONE_NAMES,
  missingRequiredBones,
  type HumanoidBoneName,
  type HumanoidEndpointName,
  type HumanoidRig,
  type HumanoidRigDescription,
  type RigBoneRest,
  type RigPose,
} from "./HumanoidRig";

const toQuat = (q: Quaternion): Quat => ({ x: q.x, y: q.y, z: q.z, w: q.w });
const toVec = (v: Vector3): Vec3 => ({ x: v.x, y: v.y, z: v.z });
const sanitize = (name: string) => name.replace(/[[\].:/]/g, "");

type BoneBinding = {
  node: Object3D;
  /** q_three = preMultiply · q_humanoidLocal (constant, from the rest pose). */
  preMultiply: Quaternion;
  restQuaternion: Quaternion;
  restPosition: Vector3;
};

/** A bone is identified by node name, or directly by its scene-graph node. */
export type NodeRef = string | Object3D;

export type GLTFRigOptions = {
  boneMap: Partial<Record<HumanoidBoneName, NodeRef>>;
  endpointMap?: Partial<Record<HumanoidEndpointName, NodeRef>>;
  /**
   * Rotation taking the model's root space into canonical space (model facing
   * +Z with its left at +X). Identity for glTF/VRM/Mixamo-style humanoids.
   */
  modelToCanonical?: Quat;
};

export class GLTFHumanoidRigAdapter implements HumanoidRig {
  readonly description: HumanoidRigDescription;
  private readonly bindings = new Map<HumanoidBoneName, BoneBinding>();
  private readonly hipsParentInverse = new Matrix4();
  private readonly hipsRestModelPosition = new Vector3();
  private readonly canonicalToModel: Quaternion;

  constructor(
    private readonly root: Object3D,
    options: GLTFRigOptions,
  ) {
    const modelToCanonical = options.modelToCanonical
      ? new Quaternion(options.modelToCanonical.x, options.modelToCanonical.y, options.modelToCanonical.z, options.modelToCanonical.w)
      : new Quaternion();
    this.canonicalToModel = modelToCanonical.clone().invert();

    const find = (ref: NodeRef) =>
      typeof ref !== "string" ? ref : (root.getObjectByName(ref) ?? root.getObjectByName(sanitize(ref)) ?? null);

    // Measure everything relative to the model root, in the rest pose.
    root.updateMatrixWorld(true);
    const rootInverse = root.matrixWorld.clone().invert();
    const modelMatrix = (o: Object3D) => rootInverse.clone().multiply(o.matrixWorld);
    const decompose = (m: Matrix4) => {
      const p = new Vector3();
      const q = new Quaternion();
      m.decompose(p, q, new Vector3());
      return { p, q };
    };

    const nodes = new Map<HumanoidBoneName, Object3D>();
    for (const bone of HUMANOID_BONE_NAMES) {
      const ref = options.boneMap[bone];
      const node = ref ? find(ref) : null;
      if (node) nodes.set(bone, node);
    }
    const boneOfNode = new Map<Object3D, HumanoidBoneName>();
    nodes.forEach((node, bone) => boneOfNode.set(node, bone));

    const bones: Partial<Record<HumanoidBoneName, RigBoneRest>> = {};
    const canonicalWorld = new Map<HumanoidBoneName, Quaternion>();
    for (const bone of HUMANOID_BONE_NAMES) {
      const node = nodes.get(bone);
      if (!node) continue;
      const { p, q } = decompose(modelMatrix(node));
      canonicalWorld.set(bone, modelToCanonical.clone().multiply(q));
      bones[bone] = {
        parent: null,
        restLocal: { x: 0, y: 0, z: 0, w: 1 },
        restWorld: toQuat(modelToCanonical.clone().multiply(q)),
        restPosition: toVec(p.clone().applyQuaternion(modelToCanonical)),
      };
    }

    for (const bone of HUMANOID_BONE_NAMES) {
      const node = nodes.get(bone);
      if (!node) continue;
      let ancestor = node.parent;
      while (ancestor && !boneOfNode.has(ancestor)) ancestor = ancestor.parent;
      const parentBone = ancestor ? boneOfNode.get(ancestor)! : null;
      const world = canonicalWorld.get(bone)!;
      const parentWorld = parentBone ? canonicalWorld.get(parentBone)! : new Quaternion();
      bones[bone]!.parent = parentBone;
      bones[bone]!.restLocal = toQuat(parentWorld.clone().invert().multiply(world));

      // Constant bridge from "local relative to humanoid parent (canonical)"
      // to "three.js local relative to the node's actual parent".
      const threeParentModel = node.parent ? decompose(modelMatrix(node.parent)).q : new Quaternion();
      const threeParentCanonical = modelToCanonical.clone().multiply(threeParentModel);
      const preMultiply = threeParentCanonical.invert().multiply(parentWorld);
      this.bindings.set(bone, {
        node,
        preMultiply,
        restQuaternion: node.quaternion.clone(),
        restPosition: node.position.clone(),
      });
    }

    const endpoints: Partial<Record<HumanoidEndpointName, Vec3>> = {};
    for (const [endpoint, ref] of Object.entries(options.endpointMap ?? {})) {
      const node = ref ? find(ref) : null;
      if (node) endpoints[endpoint as HumanoidEndpointName] = toVec(decompose(modelMatrix(node)).p.applyQuaternion(modelToCanonical));
    }

    this.description = { bones, endpoints };
    const missing = missingRequiredBones(this.description);
    if (missing.length) throw new Error(`Rig is missing required bones: ${missing.join(", ")}`);

    const hips = nodes.get("hips")!;
    if (hips.parent) this.hipsParentInverse.copy(modelMatrix(hips.parent)).invert();
    this.hipsRestModelPosition.copy(decompose(modelMatrix(hips)).p);
  }

  private readonly tmpQ = new Quaternion();
  private readonly tmpV = new Vector3();

  applyPose(pose: RigPose): void {
    for (const [bone, q] of Object.entries(pose.rotations) as [HumanoidBoneName, Quat][]) {
      const binding = this.bindings.get(bone);
      if (!binding) continue;
      this.tmpQ.set(q.x, q.y, q.z, q.w);
      binding.node.quaternion.copy(binding.preMultiply).multiply(this.tmpQ).normalize();
    }
    const hips = this.bindings.get("hips");
    if (hips) {
      const o = pose.hipsOffset;
      this.tmpV.set(o.x, o.y, o.z).applyQuaternion(this.canonicalToModel).add(this.hipsRestModelPosition);
      hips.node.position.copy(this.tmpV.applyMatrix4(this.hipsParentInverse));
    }
  }

  /** Current world position of a bone (scene space) — for debug cameras. */
  getBoneWorldPosition(bone: HumanoidBoneName, target: Vector3): Vector3 | null {
    const binding = this.bindings.get(bone);
    return binding ? binding.node.getWorldPosition(target) : null;
  }

  resetToRest(): void {
    for (const binding of this.bindings.values()) {
      binding.node.quaternion.copy(binding.restQuaternion);
      binding.node.position.copy(binding.restPosition);
    }
  }
}
