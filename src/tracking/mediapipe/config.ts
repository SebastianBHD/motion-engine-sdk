/**
 * MediaPipe Tasks Vision configuration. Asset URLs are supplied by the engine (resolved from the app's asset base
 * URL), so inference never depends on a third-party CDN at runtime.
 */
export type PoseModelVariant = "full" | "lite";

export type MediaPipeAssetUrls = {
  /** Directory of the Tasks Vision WASM fileset. */
  wasmPath: string;
  poseModels: Record<PoseModelVariant, string>;
  handModel: string;
};

export type MediaPipeTrackerOptions = {
  assets: MediaPipeAssetUrls;
  poseModel: PoseModelVariant;
  /** Prefer the GPU delegate; falls back to CPU automatically if it fails. */
  preferGpu: boolean;
  /** Run pose and hands on one pinned VideoFrame per step (falls back automatically). */
  shareFrame: boolean;
};

export const DEFAULT_MEDIAPIPE_OPTIONS: Omit<MediaPipeTrackerOptions, "assets"> = {
  poseModel: "full",
  preferGpu: true,
  shareFrame: true,
};
