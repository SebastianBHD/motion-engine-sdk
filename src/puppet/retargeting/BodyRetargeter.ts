/**
 * Body retargeting: MotionFrame body joints → target world rotations for the
 * axial skeleton, arms and legs. Continuous geometry only: every rotation is
 * derived from joint directions; there are no poses, clips or thresholds that
 * switch behaviour.
 */
import type { Quat, Vec3 } from "@/math/types";
import { frameFromDirections } from "@/math/basis";
import { angleBetweenQuats, IDENTITY, invert, mul, rotate, slerp, twistAbout } from "@/math/quat";
import { add, isFiniteVec3, lerp, length, midpoint, normalize, rejectFrom, scale, sub, UNIT_X, UNIT_Y, UNIT_Z } from "@/math/vec3";
import { smoothstep } from "@/math/scalar";
import type { BodyPose, HandPose, Joint } from "@/motion/types";
import type { HumanoidBoneName, Side } from "../rig/HumanoidRig";
import type { SolveContext } from "./SolveContext";

export type BodyRetargetOptions = {
  /** Fraction of the torso's forward/back lean given to the pelvis (rest goes to the spine). */
  pelvisTiltShare: number;
  /** Fraction of the head's rotation (relative to the chest) given to the neck. */
  neckShare: number;
  /** Maximum head rotation relative to the chest, radians. */
  maxHeadAngle: number;
  /** Fraction of hand twist (about the forearm axis) applied to the forearm. */
  forearmTwistShare: number;
  /**
   * Place the puppet's wrists where the user's wrists are (relative to the
   * shoulder centre, scaled to the puppet's arm length) with two-bone IK,
   * instead of only copying bone directions. Preserves hand–hand and
   * hand–face contact despite different body proportions.
   */
  handIk: boolean;
  /** Confidence → weight ramp. */
  confidenceLow: number;
  confidenceHigh: number;
};

export const DEFAULT_BODY_OPTIONS: BodyRetargetOptions = {
  pelvisTiltShare: 0.35,
  neckShare: 0.4,
  maxHeadAngle: (80 * Math.PI) / 180,
  forearmTwistShare: 0.5,
  handIk: true,
  confidenceLow: 0.3,
  confidenceHigh: 0.7,
};

/** Memory between frames: last good bend references for straight-limb ambiguity. */
export type LimbMemory = Partial<Record<"leftArm" | "rightArm" | "leftLeg" | "rightLeg", Vec3>>;

export class BodyRetargeter {
  constructor(
    public options: BodyRetargetOptions = DEFAULT_BODY_OPTIONS,
    private readonly memory: LimbMemory = {},
  ) {}

  resetMemory(): void {
    for (const k of Object.keys(this.memory) as (keyof LimbMemory)[]) delete this.memory[k];
  }

  private weight(...joints: Joint[]): number {
    const c = Math.min(...joints.map((j) => j.confidence));
    return smoothstep(this.options.confidenceLow, this.options.confidenceHigh, c);
  }

  /** Solves hips, spine chain, neck and head. Returns the torso (chest) delta for later use. */
  solveAxial(ctx: SolveContext, body: BodyPose): { hipsDelta: Quat; torsoDelta: Quat } {
    const o = this.options;
    const rp = (b: HumanoidBoneName) => ctx.restPosition(b)!;

    // --- Rest measurements (same recipes as the targets below) -------------
    const restHipLine = sub(rp("leftUpperLeg"), rp("rightUpperLeg"));
    const restHipMid = midpoint(rp("leftUpperLeg"), rp("rightUpperLeg"));
    const restShoulderMid = midpoint(rp("leftUpperArm"), rp("rightUpperArm"));
    const restShoulderLine = sub(rp("leftUpperArm"), rp("rightUpperArm"));
    const restTorsoUp = sub(restShoulderMid, restHipMid);

    // --- Pelvis ------------------------------------------------------------
    const hipLine = sub(body.leftHip.position, body.rightHip.position);
    const shoulderMid = midpoint(body.leftShoulder.position, body.rightShoulder.position);
    const hipMid = midpoint(body.leftHip.position, body.rightHip.position);
    const torsoUp = sub(shoulderMid, hipMid);
    const pelvisUp = (up: Vec3) => lerp(UNIT_Y, normalize(up) ?? UNIT_Y, o.pelvisTiltShare);

    const restPelvisFrame = frameFromDirections(restHipLine, pelvisUp(restTorsoUp));
    const targetPelvisFrame = frameFromDirections(hipLine, pelvisUp(torsoUp));
    const hipsWeight = this.weight(body.leftHip, body.rightHip);
    let hipsDelta: Quat = IDENTITY;
    if (restPelvisFrame && targetPelvisFrame) {
      hipsDelta = slerp(IDENTITY, mul(targetPelvisFrame, invert(restPelvisFrame)), hipsWeight);
    }
    ctx.setFromDelta("hips", hipsDelta, 1);

    // --- Torso (distributed over the spine chain) --------------------------
    // The torso's up direction needs the hips. When they are not visible
    // (close to the camera) their estimate is unreliable, so the up axis
    // falls back to vertical and only the shoulder line (yaw/roll) is used.
    const trustedUp = (up: Vec3) => lerp(UNIT_Y, normalize(up) ?? UNIT_Y, hipsWeight);
    const restTorsoFrame = frameFromDirections(restShoulderLine, trustedUp(restTorsoUp));
    const targetTorsoFrame = frameFromDirections(
      sub(body.leftShoulder.position, body.rightShoulder.position),
      trustedUp(torsoUp),
    );
    const torsoWeight = this.weight(body.leftShoulder, body.rightShoulder);
    let torsoDelta: Quat = hipsDelta;
    if (restTorsoFrame && targetTorsoFrame) {
      const full = mul(targetTorsoFrame, invert(restTorsoFrame));
      torsoDelta = slerp(hipsDelta, full, torsoWeight);
    }
    // Δ_k = H · E^(k/n) with E = H⁻¹ · T, so the last spine bone reaches T exactly.
    const relative = mul(invert(hipsDelta), torsoDelta);
    const chain = (["spine", "chest", "upperChest"] as const).filter((b) => ctx.has(b));
    chain.forEach((bone, i) => {
      ctx.setFromDelta(bone, mul(hipsDelta, slerp(IDENTITY, relative, (i + 1) / chain.length)), 1);
    });

    // Clavicles follow the chest.
    for (const s of ["left", "right"] as const) ctx.setFromDelta(`${s}Shoulder`, null, 0);

    // --- Neck & head -------------------------------------------------------
    // Rest head frame: the rig faces canonical +Z with its left at +X.
    const restHeadFrame = frameFromDirections(UNIT_X, UNIT_Z)!;
    const earMid = midpoint(body.leftEar.position, body.rightEar.position);
    const eyeMid = midpoint(body.leftEye.position, body.rightEye.position);
    const targetHeadFrame = frameFromDirections(
      sub(body.leftEar.position, body.rightEar.position),
      sub(eyeMid, earMid),
    );
    const headWeight = this.weight(body.leftEar, body.rightEar, body.leftEye, body.rightEye);
    let headDelta = torsoDelta;
    if (targetHeadFrame) {
      let relativeHead = mul(invert(torsoDelta), mul(targetHeadFrame, invert(restHeadFrame)));
      const angle = angleBetweenQuats(IDENTITY, relativeHead);
      if (angle > o.maxHeadAngle) relativeHead = slerp(IDENTITY, relativeHead, o.maxHeadAngle / angle);
      headDelta = mul(torsoDelta, slerp(IDENTITY, relativeHead, headWeight));
    }
    const headRelative = mul(invert(torsoDelta), headDelta);
    ctx.setFromDelta("neck", mul(torsoDelta, slerp(IDENTITY, headRelative, o.neckShare)), 1);
    ctx.setFromDelta("head", headDelta, 1);

    return { hipsDelta, torsoDelta };
  }

  /**
   * Upper arm from shoulder→elbow with its twist fixed by the elbow bend plane,
   * forearm aimed at the wrist, hand oriented from the palm (hand tracker if
   * available, else the body model's coarse knuckles).
   */
  solveArm(ctx: SolveContext, body: BodyPose, hand: HandPose | null, side: Side, torsoDelta: Quat): void {
    const s = side;
    const upper = `${s}UpperArm` as const;
    const lower = `${s}LowerArm` as const;
    const handBone = `${s}Hand` as const;
    const shoulder = body[`${s}Shoulder`];
    const elbow = body[`${s}Elbow`];
    const wrist = body[`${s}Wrist`];

    // Upper arm: rest bend direction is "forward" (elbow flexion in a T-pose
    // brings the forearm toward +Z), carried along with the chest.
    const restUpperDir = ctx.restDirection(upper, lower);
    const restBend = UNIT_Z;
    const armWeight = this.weight(shoulder, elbow);
    const bend = this.bendReference(
      `${side}Arm`,
      sub(elbow.position, shoulder.position),
      sub(wrist.position, elbow.position),
      rotate(torsoDelta, restBend),
      this.weight(wrist),
    );
    // Segment directions to reproduce: the user's own, or — with hand IK — the
    // puppet-proportioned arm that puts the puppet's wrist where the user's is.
    const ik = bend && this.options.handIk ? this.armIk(ctx, body, hand, side, bend) : null;
    const upperDir = ik ? ik.upperDir : sub(elbow.position, shoulder.position);
    const lowerDir = ik ? ik.lowerDir : sub(wrist.position, elbow.position);
    const bendDir = ik ? ik.pole : bend;

    const restFrame = restUpperDir ? frameFromDirections(restUpperDir, restBend) : null;
    const targetFrame = bendDir ? frameFromDirections(upperDir, bendDir) : null;
    if (restFrame && targetFrame) {
      ctx.setFromDelta(upper, mul(targetFrame, invert(restFrame)), armWeight);
    } else {
      ctx.aim(upper, restUpperDir, upperDir, armWeight);
    }

    // Forearm: hinge-like aim at the wrist.
    const restLowerDir = ctx.restDirection(lower, handBone);
    ctx.aim(lower, restLowerDir, lowerDir, this.weight(elbow, wrist));

    // Hand orientation.
    const handDelta = this.handDelta(ctx, body, hand, side);
    if (handDelta) {
      ctx.setFromDelta(handBone, handDelta.delta, handDelta.weight);
      this.shareTwistWithForearm(ctx, lower, handBone, restLowerDir);
    } else {
      ctx.setFromDelta(handBone, null, 0);
    }
  }

  /**
   * Two-bone IK for one arm. Target: the user's wrist relative to the user's
   * shoulder centre, scaled by (puppet arm length / user arm length), placed
   * relative to the PUPPET's shoulder centre. Using one shared reference and
   * scale for both arms keeps touching wrists touching. The elbow is placed so
   * the forearm bends the way the user's does (`userBend`). Returns null when the
   * required joints are unreliable (the caller then copies directions).
   */
  private armIk(
    ctx: SolveContext,
    body: BodyPose,
    hand: HandPose | null,
    side: Side,
    userBend: Vec3,
  ): { upperDir: Vec3; lowerDir: Vec3; pole: Vec3 } | null {
    const reliable = (...j: Joint[]) => this.weight(...j) >= 0.5;
    const s = side;
    // Wrist target: the observed hand's own wrist (placed from its precise image
    // position) when available, else the body model's wrist.
    const handWrist = hand && hand.confidence >= 0.5 && isFiniteVec3(hand.wrist.position) ? hand.wrist.position : null;
    if (!reliable(body.leftShoulder, body.rightShoulder, body[`${s}Elbow`])) return null;
    if (!handWrist && !reliable(body[`${s}Wrist`])) return null;
    const wristTarget = handWrist ?? body[`${s}Wrist`].position;

    // User arm length (average of reliable arms) → scale into puppet proportions.
    const armLen = (a: "left" | "right") =>
      reliable(body[`${a}Shoulder`], body[`${a}Elbow`], body[`${a}Wrist`])
        ? length(sub(body[`${a}Elbow`].position, body[`${a}Shoulder`].position)) +
          length(sub(body[`${a}Wrist`].position, body[`${a}Elbow`].position))
        : null;
    const lens = [armLen("left"), armLen("right")].filter((v): v is number => v !== null && v > 1e-3);
    if (lens.length === 0) return null;
    const userArm = lens.reduce((x, y) => x + y, 0) / lens.length;

    const upper = `${s}UpperArm` as const;
    const lower = `${s}LowerArm` as const;
    const a = ctx.restLength(upper, lower);
    const b = ctx.restLength(lower, `${s}Hand`);
    if (!(a > 1e-4 && b > 1e-4)) return null;
    const k = Math.min(2, Math.max(0.5, (a + b) / userArm));

    const userCenter = midpoint(body.leftShoulder.position, body.rightShoulder.position);
    const puppetCenter = midpoint(ctx.worldPosition("leftUpperArm"), ctx.worldPosition("rightUpperArm"));
    const target = add(puppetCenter, scale(sub(wristTarget, userCenter), k));

    const S = ctx.worldPosition(upper);
    const toTarget = sub(target, S);
    const dir = normalize(toTarget);
    if (!dir) return null;
    const pole = normalize(rejectFrom(userBend, dir));
    if (!pole) return null;
    // Law of cosines with the reach clamped to what the puppet's arm can do.
    const d = Math.min(a + b - 1e-4, Math.max(Math.abs(a - b) + 1e-4, length(toTarget)));
    const cosA = Math.min(1, Math.max(-1, (a * a + d * d - b * b) / (2 * a * d)));
    const sinA = Math.sqrt(1 - cosA * cosA);
    // `userBend` is where the FOREARM swings, so the elbow sits on the opposite
    // side of the shoulder→wrist line.
    const elbowPos = add(S, sub(scale(dir, a * cosA), scale(pole, a * sinA)));
    const wristPos = add(S, scale(dir, d));
    const upperDir = sub(elbowPos, S);
    const lowerDir = sub(wristPos, elbowPos);
    // Bend plane of the solved arm (forearm component orthogonal to the upper arm).
    const upperUnit = normalize(upperDir);
    const solvedBend = upperUnit ? normalize(rejectFrom(lowerDir, upperUnit)) : null;
    return { upperDir, lowerDir, pole: solvedBend ?? pole };
  }

  solveLeg(ctx: SolveContext, body: BodyPose, side: Side): void {
    const s = side;
    const upper = `${s}UpperLeg` as const;
    const lower = `${s}LowerLeg` as const;
    const foot = `${s}Foot` as const;
    const hip = body[`${s}Hip`];
    const knee = body[`${s}Knee`];
    const ankle = body[`${s}Ankle`];
    const toe = body[`${s}Toe`];

    // Knee flexion moves the shin backward relative to the thigh: rest bend = −Z.
    const restUpperDir = ctx.restDirection(upper, lower);
    const restBend = scale(UNIT_Z, -1);
    const hipsDelta = mul(ctx.world.get("hips") ?? IDENTITY, invert(ctx.rig.bones.hips!.restWorld));
    const bend = this.bendReference(
      `${side}Leg`,
      sub(knee.position, hip.position),
      sub(ankle.position, knee.position),
      rotate(hipsDelta, restBend),
      this.weight(ankle),
    );
    const legWeight = this.weight(hip, knee);
    const restFrame = restUpperDir ? frameFromDirections(restUpperDir, restBend) : null;
    const targetFrame = bend ? frameFromDirections(sub(knee.position, hip.position), bend) : null;
    if (restFrame && targetFrame) {
      ctx.setFromDelta(upper, mul(targetFrame, invert(restFrame)), legWeight);
    } else {
      ctx.aim(upper, restUpperDir, sub(knee.position, hip.position), legWeight);
    }

    ctx.aim(lower, ctx.restDirection(lower, foot), sub(ankle.position, knee.position), this.weight(knee, ankle));

    const toesBone = `${s}Toes` as const;
    const restFootDir = ctx.has(toesBone) ? ctx.restDirection(foot, toesBone) : null;
    ctx.aim(foot, restFootDir, sub(toe.position, ankle.position), this.weight(ankle, toe));
    if (ctx.has(toesBone)) ctx.setFromDelta(toesBone, null, 0);
  }

  /**
   * Direction of limb bending, orthogonal to the proximal segment. When the
   * limb is nearly straight the bend plane is undefined; we then keep the last
   * reliable reference (stable), falling back to the rest convention.
   */
  private bendReference(
    key: keyof LimbMemory,
    proximal: Vec3,
    distal: Vec3,
    fallback: Vec3,
    distalWeight: number,
  ): Vec3 | null {
    const axis = normalize(proximal);
    if (!axis) return null;
    const bent = rejectFrom(distal, axis);
    const distalLen = length(distal);
    const sine = distalLen > 1e-6 ? length(bent) / distalLen : 0;
    // Fully trusted above ~25° of flexion, ignored below ~8°.
    const w = smoothstep(0.14, 0.42, sine) * distalWeight;
    const previous = this.memory[key] ?? fallback;
    const prevOrtho = normalize(rejectFrom(previous, axis)) ?? normalize(rejectFrom(fallback, axis));
    const bentDir = normalize(bent);
    let ref: Vec3 | null;
    if (bentDir && prevOrtho) ref = normalize(add(scale(bentDir, w), scale(prevOrtho, 1 - w)));
    else ref = bentDir ?? prevOrtho;
    if (ref) this.memory[key] = ref;
    return ref;
  }

  /** World delta for the hand bone from palm geometry, or null if unavailable. */
  private handDelta(
    ctx: SolveContext,
    body: BodyPose,
    hand: HandPose | null,
    side: Side,
  ): { delta: Quat; weight: number } | null {
    const s = side;
    const handBone = `${s}Hand` as const;
    const indexBone = `${s}IndexProximal` as const;
    const pinkyBone = `${s}PinkyProximal` as const;
    if (!ctx.has(indexBone) || !ctx.has(pinkyBone)) return null;

    // Palm frame recipe: primary = wrist → knuckle midpoint, secondary = pinky → index knuckle.
    const restIndex = ctx.restPosition(indexBone)!;
    const restPinky = ctx.restPosition(pinkyBone)!;
    const restFrame = frameFromDirections(
      sub(midpoint(restIndex, restPinky), ctx.restPosition(handBone)!),
      sub(restIndex, restPinky),
    );
    if (!restFrame) return null;

    let wrist: Vec3, index: Vec3, pinky: Vec3, weight: number;
    if (hand && hand.confidence > 0) {
      wrist = hand.wrist.position;
      index = hand.index.mcp.position;
      pinky = hand.pinky.mcp.position;
      weight = this.weight(hand.wrist, hand.index.mcp, hand.pinky.mcp) * Math.min(1, hand.confidence * 1.5);
    } else {
      const w = body[`${s}Wrist`];
      const i = body[`${s}IndexKnuckle`];
      const p = body[`${s}PinkyKnuckle`];
      wrist = w.position;
      index = i.position;
      pinky = p.position;
      // The body model's hand keypoints are coarse: trust them less.
      weight = 0.6 * this.weight(w, i, p);
    }
    const target = frameFromDirections(sub(midpoint(index, pinky), wrist), sub(index, pinky));
    if (!target || weight <= 0) return null;
    return { delta: mul(target, invert(restFrame)), weight };
  }

  /** Moves part of the hand's twist about the forearm axis into the forearm (less candy-wrapping). */
  private shareTwistWithForearm(
    ctx: SolveContext,
    lower: HumanoidBoneName,
    hand: HumanoidBoneName,
    restLowerDir: Vec3 | null,
  ): void {
    const share = this.options.forearmTwistShare;
    const forearmWorld = ctx.world.get(lower);
    const handWorld = ctx.world.get(hand);
    const rest = ctx.rig.bones[lower];
    if (!forearmWorld || !handWorld || !rest || !restLowerDir || share <= 0) return;
    const axisLocal = normalize(rotate(invert(rest.restWorld), restLowerDir));
    if (!axisLocal) return;
    const handInForearm = mul(invert(forearmWorld), handWorld);
    const twist = twistAbout(handInForearm, axisLocal);
    ctx.setWorld(lower, mul(forearmWorld, slerp(IDENTITY, twist, share)));
    ctx.setWorld(hand, handWorld); // unchanged world target; its local is recomputed later
  }
}

