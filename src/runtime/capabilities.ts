/**
 * Model capabilities, declared separately from the TrackingMode itself: the mode never changes what a model is fed,
 * it only decides whether the model may run at all.
 *
 *   mode        pose tracking  hand tracking  Body Actions V1                  Hand Gestures V2
 *   fullBody    on             on             on, only when Full Body ready    on whenever ≥ 1 valid hand
 *   upperBody   on             on             off (capability: Full Body)      on
 *   handsOnly   on (*)         on             off                              on
 *
 * (*) Pose stays on in Hands Only: hand-side assignment uses the (plausibility-gated) body as its strongest
 * evidence (tracking/HandSideTracker.ts). Disabling it would change hand tracks; correctness first.
 */
import { TRACKING_MODES, type TrackingMode } from "@/motion/trackingMode";

export type ModelCapability = {
  model: string;
  /** Tracking modes in which the model may run at all. */
  modes: readonly TrackingMode[];
  /** Human-readable input requirement. */
  requires: string;
};

/** Body Actions V1 was trained on complete NTU skeletons (≥ 99.995 % valid joints): Full Body only. */
export const BODY_ACTION_V1_CAPABILITY = {
  model: "Body Actions V1", modes: ["fullBody"], requires: "Full Body", requiresFullBody: true,
} as const satisfies ModelCapability & { requiresFullBody: true };

/** Hand Gestures (V2) needs at least one valid hand, in every mode. Body readiness never gates it. */
export const HAND_GESTURE_V1_CAPABILITY = {
  model: "Hand Gestures V2", modes: TRACKING_MODES, requires: "≥ 1 valid hand", minValidHands: 1,
} as const satisfies ModelCapability & { minValidHands: 1 };

export const modelEnabledIn = (capability: ModelCapability, mode: TrackingMode) => capability.modes.includes(mode);
/** Pose tracking is required in every V1 mode (see the header note on hand-side assignment). */
export const POSE_TRACKING_REQUIRED: Readonly<Record<TrackingMode, boolean>> = { fullBody: true, upperBody: true, handsOnly: true };
