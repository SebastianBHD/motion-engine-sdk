/**
 * Per-update workspace for the retargeting solvers.
 *
 * Solvers write TARGET WORLD rotations (canonical space) for bones in
 * parent-before-child order. The core identity used everywhere:
 *
 *   worldTarget = Δ · restWorld          Δ = world-space rotation carrying the
 *                                           rest configuration onto the target
 *   local       = parentWorld⁻¹ · worldTarget
 *
 * Δ always comes from comparing a rest measurement and a target measurement
 * built with the same recipe, so no bone-axis convention is ever assumed.
 */
import type { Quat, Vec3 } from "@/math/types";
import { fromUnitVectors, IDENTITY, invert, isFiniteQuat, mul, normalizeQuat, rotate, slerp } from "@/math/quat";
import { add, direction, normalize, sub } from "@/math/vec3";
import { clamp01 } from "@/math/scalar";
import type { HumanoidBoneName, HumanoidRigDescription } from "../rig/HumanoidRig";

export class SolveContext {
  readonly world = new Map<HumanoidBoneName, Quat>();

  constructor(readonly rig: HumanoidRigDescription) {}

  has(bone: HumanoidBoneName): boolean {
    return !!this.rig.bones[bone];
  }

  restPosition(bone: HumanoidBoneName): Vec3 | null {
    return this.rig.bones[bone]?.restPosition ?? null;
  }

  /** Target world rotation of the humanoid parent (identity for the root). */
  parentWorld(bone: HumanoidBoneName): Quat {
    const parent = this.rig.bones[bone]?.parent;
    if (!parent) return IDENTITY;
    return this.world.get(parent) ?? this.followWorld(parent);
  }

  /** World rotation the bone has if it keeps its rest local rotation under its current parent. */
  followWorld(bone: HumanoidBoneName): Quat {
    const rest = this.rig.bones[bone];
    if (!rest) return IDENTITY;
    return mul(this.parentWorld(bone), rest.restLocal);
  }

  /**
   * Sets a bone from a world-space delta Δ, blended toward "follow parent at
   * rest" by `weight` ∈ [0, 1] (0 = unconstrained by tracking).
   */
  setFromDelta(bone: HumanoidBoneName, delta: Quat | null, weight: number): void {
    const rest = this.rig.bones[bone];
    if (!rest) return;
    const follow = this.followWorld(bone);
    const w = clamp01(weight);
    if (!delta || !isFiniteQuat(delta) || w <= 0) {
      this.world.set(bone, follow);
      return;
    }
    const target = mul(delta, rest.restWorld);
    this.world.set(bone, w >= 1 ? normalizeQuat(target) : slerp(follow, target, w));
  }

  setWorld(bone: HumanoidBoneName, world: Quat): void {
    if (this.has(bone) && isFiniteQuat(world)) this.world.set(bone, normalizeQuat(world));
  }

  /**
   * Minimal-twist aim: rotates the bone (from its follow-parent pose) so that
   * its rest bone direction points along `targetDir`. Twist is inherited from
   * the parent — right for hinge-like joints and finger segments.
   */
  aim(bone: HumanoidBoneName, restDirWorld: Vec3 | null, targetDir: Vec3 | null, weight: number): void {
    const rest = this.rig.bones[bone];
    if (!rest) return;
    const follow = this.followWorld(bone);
    const restDir = restDirWorld ? normalize(restDirWorld) : null;
    const target = targetDir ? normalize(targetDir) : null;
    const w = clamp01(weight);
    if (!restDir || !target || w <= 0) {
      this.world.set(bone, follow);
      return;
    }
    // Where the bone currently points when merely following its parent.
    const currentDir = rotate(mul(follow, invert(rest.restWorld)), restDir);
    const swing = fromUnitVectors(currentDir, target);
    const aimed = mul(swing, follow);
    this.world.set(bone, w >= 1 ? normalizeQuat(aimed) : slerp(follow, aimed, w));
  }

  /** Rest direction from one bone's joint to another's (or to an explicit point). */
  restDirection(from: HumanoidBoneName, to: HumanoidBoneName | Vec3 | null | undefined): Vec3 | null {
    const a = this.restPosition(from);
    const b = typeof to === "string" ? this.restPosition(to) : to ?? null;
    return a && b ? direction(a, b) : null;
  }

  /**
   * Forward kinematics: world position of a bone's joint under the CURRENT
   * target rotations of its ancestors (rig canonical space, hips at rest).
   */
  worldPosition(bone: HumanoidBoneName): Vec3 {
    const rest = this.rig.bones[bone];
    if (!rest) return { x: 0, y: 0, z: 0 };
    if (!rest.parent) return { ...rest.restPosition };
    const parentRest = this.rig.bones[rest.parent]!;
    const parentDelta = mul(this.world.get(rest.parent) ?? this.followWorld(rest.parent), invert(parentRest.restWorld));
    return add(this.worldPosition(rest.parent), rotate(parentDelta, sub(rest.restPosition, parentRest.restPosition)));
  }

  /** Rest distance between two bones' joints. */
  restLength(from: HumanoidBoneName, to: HumanoidBoneName): number {
    const a = this.restPosition(from);
    const b = this.restPosition(to);
    return a && b ? Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) : 0;
  }

  /** Local rotation (relative to the humanoid parent) implied by the current world targets. */
  localRotation(bone: HumanoidBoneName): Quat {
    const world = this.world.get(bone) ?? this.followWorld(bone);
    return normalizeQuat(mul(invert(this.parentWorld(bone)), world));
  }

  reset(): void {
    this.world.clear();
  }
}
