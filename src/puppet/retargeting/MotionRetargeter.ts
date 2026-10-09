/**
 * MotionFrame → RigPose.
 *
 * Pure TypeScript (no three.js): consumes the canonical MotionFrame and a
 * HumanoidRigDescription, produces local rotations for the rig adapter.
 *
 * Per update:
 *  1. Solvers compute target world rotations (parents first), each blended
 *     toward "rest relative to parent" by joint confidence.
 *  2. Targets are converted to local rotations.
 *  3. Each bone eases toward its target (frame-rate independent slerp) with a
 *     maximum angular speed — this interpolates between tracker updates (the
 *     renderer runs faster than tracking), removes snapping on re-acquisition,
 *     and makes tracking loss decay smoothly to neutral.
 *  4. Everything is validated: non-finite results fall back to the rest pose.
 */
import type { Quat, Vec3 } from "@/math/types";
import { angleBetweenQuats, cloneQuat, isFiniteQuat, normalizeQuat, rotateTowards, slerp } from "@/math/quat";
import { isFiniteVec3, length, lerp, scale, sub } from "@/math/vec3";
import { clamp01, expBlend } from "@/math/scalar";
import type { MotionFrame } from "@/motion/types";
import { HUMANOID_BONE_NAMES, type HumanoidBoneName, type HumanoidRigDescription, type RigPose } from "../rig/HumanoidRig";
import { BodyRetargeter, DEFAULT_BODY_OPTIONS, type BodyRetargetOptions } from "./BodyRetargeter";
import { HandRetargeter } from "./HandRetargeter";
import { presentFrameForPuppet } from "./puppetPresentation";
import type { TrackingMode } from "@/motion/trackingMode";
import { SolveContext } from "./SolveContext";

export type RetargetOptions = {
  /** Rate (1/s) at which bones converge to their targets. Higher = snappier. */
  responseRate: number;
  /** Maximum bone rotation speed, rad/s. Prevents instantaneous flips. */
  maxAngularSpeed: number;
  /** Apply root translation (jumps, stepping) to the hips. */
  applyRootMotion: boolean;
  /** Scale applied to root depth motion (monocular z is noisy). */
  rootDepthScale: number;
  /** Maximum hips offset from rest, meters. */
  maxRootOffset: number;
  /** Which body parts the puppet imitates — the app's TrackingMode (see puppetPresentation.ts). */
  trackingMode: TrackingMode;
  body: BodyRetargetOptions;
};

export const DEFAULT_RETARGET_OPTIONS: RetargetOptions = {
  responseRate: 25,
  maxAngularSpeed: 4 * Math.PI,
  applyRootMotion: true,
  rootDepthScale: 0.5,
  maxRootOffset: 1.5,
  trackingMode: "fullBody",
  body: DEFAULT_BODY_OPTIONS,
};

export class MotionRetargeter {
  private readonly ctx: SolveContext;
  private readonly body: BodyRetargeter;
  private readonly hands = new HandRetargeter();
  private readonly current = new Map<HumanoidBoneName, Quat>();
  private readonly bones: HumanoidBoneName[];
  private options: RetargetOptions;

  private rootReference: Vec3 | null = null;
  private hipsOffset: Vec3 = { x: 0, y: 0, z: 0 };

  constructor(
    private readonly rig: HumanoidRigDescription,
    options: Partial<RetargetOptions> = {},
  ) {
    this.options = { ...DEFAULT_RETARGET_OPTIONS, ...options };
    this.ctx = new SolveContext(rig);
    this.body = new BodyRetargeter(this.options.body);
    // HUMANOID_BONE_NAMES is ordered parents-before-children.
    this.bones = HUMANOID_BONE_NAMES.filter((b) => !!rig.bones[b]);
    this.reset();
  }

  setOptions(options: Partial<RetargetOptions>): void {
    this.options = { ...this.options, ...options };
    this.body.options = this.options.body;
  }

  /** Back to rest pose; forgets root reference and limb memory. */
  reset(): void {
    this.current.clear();
    for (const bone of this.bones) this.current.set(bone, cloneQuat(this.rig.bones[bone]!.restLocal));
    this.rootReference = null;
    this.hipsOffset = { x: 0, y: 0, z: 0 };
    this.body.resetMemory();
  }

  /**
   * Advances the puppet by `dtSec` toward the pose described by `frame`
   * (`null` = no data yet → ease toward rest).
   */
  update(motion: MotionFrame | null, dtSec: number): RigPose {
    const dt = Math.min(Math.max(dtSec, 0), 0.1);
    const frame = motion ? presentFrameForPuppet(motion, this.options.trackingMode) : null;
    const targets = this.solveTargets(frame);

    const alpha = expBlend(this.options.responseRate, dt);
    const maxStep = this.options.maxAngularSpeed * dt;
    const rotations: Partial<Record<HumanoidBoneName, Quat>> = {};
    for (const bone of this.bones) {
      const rest = this.rig.bones[bone]!.restLocal;
      const prev = this.current.get(bone) ?? rest;
      const target = targets.get(bone) ?? rest;
      let next = slerp(prev, target, alpha);
      if (angleBetweenQuats(prev, next) > maxStep) next = rotateTowards(prev, target, maxStep);
      next = isFiniteQuat(next) ? normalizeQuat(next) : cloneQuat(rest);
      this.current.set(bone, next);
      rotations[bone] = next;
    }

    this.updateRoot(frame, dt);
    return { rotations, hipsOffset: { ...this.hipsOffset } };
  }

  private solveTargets(frame: MotionFrame | null): Map<HumanoidBoneName, Quat> {
    const out = new Map<HumanoidBoneName, Quat>();
    if (!frame) return out; // empty → every bone eases to rest
    const ctx = this.ctx;
    ctx.reset();
    const { torsoDelta } = this.body.solveAxial(ctx, frame.body);
    this.body.solveArm(ctx, frame.body, frame.leftHand, "left", torsoDelta);
    this.body.solveArm(ctx, frame.body, frame.rightHand, "right", torsoDelta);
    this.hands.solveFingers(ctx, frame.leftHand, "left");
    this.hands.solveFingers(ctx, frame.rightHand, "right");
    this.body.solveLeg(ctx, frame.body, "left");
    this.body.solveLeg(ctx, frame.body, "right");
    for (const bone of this.bones) {
      const local = ctx.localRotation(bone);
      if (isFiniteQuat(local)) out.set(bone, local);
    }
    return out;
  }

  private updateRoot(frame: MotionFrame | null, dt: number): void {
    const o = this.options;
    let target: Vec3 = { x: 0, y: 0, z: 0 };
    const root = frame?.root;
    const w = root ? clamp01((root.confidence - 0.3) / 0.4) : 0;
    if (o.applyRootMotion && root && isFiniteVec3(root.position) && w > 0) {
      // The first confident root sample becomes "standing at the origin".
      if (!this.rootReference) this.rootReference = { ...root.position };
      const d = sub(root.position, this.rootReference);
      let offset = { x: d.x, y: d.y, z: d.z * o.rootDepthScale };
      const len = length(offset);
      if (len > o.maxRootOffset) offset = scale(offset, o.maxRootOffset / len);
      target = scale(offset, w);
    }
    const next = lerp(this.hipsOffset, target, expBlend(o.responseRate, dt));
    this.hipsOffset = isFiniteVec3(next) ? next : { x: 0, y: 0, z: 0 };
  }
}
