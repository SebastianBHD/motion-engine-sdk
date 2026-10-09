/**
 * Composition root: the single place that decides WHICH tracking provider the engine uses. Swapping MediaPipe for
 * another estimator means changing this factory — nothing else.
 */
import { MediaPipeMotionTracker } from "@/tracking/mediapipe/MediaPipeMotionTracker";
import type { MediaPipeAssetUrls, PoseModelVariant } from "@/tracking/mediapipe/config";
import type { MotionTracker } from "@/tracking/types/MotionTracker";

export type TrackerConfig = { assets: MediaPipeAssetUrls; poseModel: PoseModelVariant; preferGpu: boolean };

export function createMotionTracker(config: TrackerConfig): MotionTracker {
  return new MediaPipeMotionTracker(config);
}
