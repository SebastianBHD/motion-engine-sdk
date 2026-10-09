/**
 * All assets are served from this app's own origin (see scripts/setup-assets.mjs),
 * so inference never depends on a third-party CDN at runtime.
 */
export const MEDIAPIPE_WASM_PATH = "/mediapipe/wasm";

export const POSE_MODELS = {
  full: "/mediapipe/models/pose_landmarker_full.task",
  lite: "/mediapipe/models/pose_landmarker_lite.task",
} as const;
export type PoseModelVariant = keyof typeof POSE_MODELS;

export const HAND_MODEL = "/mediapipe/models/hand_landmarker.task";

export type MediaPipeTrackerOptions = {
  poseModel: PoseModelVariant;
  /** Prefer the GPU delegate; falls back to CPU automatically if it fails. */
  preferGpu: boolean;
  /** Run pose and hands on one pinned VideoFrame per step (falls back automatically). */
  shareFrame: boolean;
};

export const DEFAULT_MEDIAPIPE_OPTIONS: MediaPipeTrackerOptions = {
  poseModel: "full",
  preferGpu: true,
  shareFrame: true,
};
