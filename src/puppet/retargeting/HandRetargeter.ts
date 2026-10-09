/**
 * Finger retargeting: each finger segment is aimed along the corresponding
 * pair of consecutive hand joints (base→next), parent before child. The hand
 * bone already carries the full palm orientation, so each segment only needs a
 * minimal-twist swing, which captures both flexion and abduction.
 *
 * Pure geometry: an extended finger stays extended because its joints are
 * collinear; a curled finger curls because its joints are. No gesture logic.
 */
import { sub } from "@/math/vec3";
import { smoothstep } from "@/math/scalar";
import type { FingerName, HandPose } from "@/motion/types";
import { FINGER_NAMES } from "@/motion/types";
import { fingerChain } from "@/motion/topology";
import type { HumanoidBoneName, HumanoidEndpointName, Side } from "../rig/HumanoidRig";
import type { SolveContext } from "./SolveContext";

const SEGMENTS: Record<FingerName, [string, string, string]> = {
  thumb: ["ThumbMetacarpal", "ThumbProximal", "ThumbDistal"],
  index: ["IndexProximal", "IndexIntermediate", "IndexDistal"],
  middle: ["MiddleProximal", "MiddleIntermediate", "MiddleDistal"],
  ring: ["RingProximal", "RingIntermediate", "RingDistal"],
  pinky: ["PinkyProximal", "PinkyIntermediate", "PinkyDistal"],
};

const TIP: Record<FingerName, string> = {
  thumb: "ThumbTip",
  index: "IndexTip",
  middle: "MiddleTip",
  ring: "RingTip",
  pinky: "PinkyTip",
};

export class HandRetargeter {
  constructor(
    private confidenceLow = 0.2,
    private confidenceHigh = 0.6,
  ) {}

  solveFingers(ctx: SolveContext, hand: HandPose | null, side: Side): void {
    for (const finger of FINGER_NAMES) {
      const bones = SEGMENTS[finger].map((b) => `${side}${b}` as HumanoidBoneName);
      if (!hand) {
        // Unobserved hand: fingers relax back to the rig's rest shape.
        for (const bone of bones) ctx.setFromDelta(bone, null, 0);
        continue;
      }
      const joints = fingerChain(hand, finger);
      const tip = ctx.rig.endpoints[`${side}${TIP[finger]}` as HumanoidEndpointName];
      for (let i = 0; i < 3; i++) {
        const bone = bones[i];
        if (!ctx.has(bone)) continue;
        const next = i < 2 ? bones[i + 1] : null;
        // Rest direction of this segment: to the next bone, or to the tip endpoint,
        // or (no tip in the rig) continue the previous segment's direction.
        const restDir =
          next && ctx.has(next)
            ? ctx.restDirection(bone, next)
            : tip
              ? ctx.restDirection(bone, tip)
              : ctx.restDirection(bones[Math.max(0, i - 1)], bone);
        const a = joints[i];
        const b = joints[i + 1];
        const weight =
          smoothstep(this.confidenceLow, this.confidenceHigh, Math.min(a.confidence, b.confidence)) *
          smoothstep(0, 0.5, hand.confidence);
        ctx.aim(bone, restDir, sub(b.position, a.position), weight);
      }
    }
  }
}
