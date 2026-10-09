/**
 * Composition root: the single place that decides WHICH tracking provider the
 * application uses. Swapping MediaPipe for another estimator means changing
 * this factory — nothing else.
 */
import { MediaPipeMotionTracker } from "@/tracking/mediapipe/MediaPipeMotionTracker";
import type { MotionTracker } from "@/tracking/types/MotionTracker";

export function createMotionTracker(): MotionTracker {
  return new MediaPipeMotionTracker({ poseModel: "full", preferGpu: true });
}
