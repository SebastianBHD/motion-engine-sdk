/**
 * Runtime asset locations. Every file the engine fetches at runtime lives under ONE base URL that the consuming app
 * serves itself (`npx motion-engine-sdk copy-assets <dir>`), so the default engine never contacts a third party.
 *
 * The layout below is the contract with scripts/stage-assets.mjs (which builds dist/assets/) and the copy-assets CLI;
 * tests/engine/assets.test.ts checks that the staged directory contains every path listed here.
 */

/** Default base URL: the app serves the copied assets at `/motion-engine/`. */
export const DEFAULT_ASSET_BASE_URL = "/motion-engine/";

/** Paths relative to the asset base URL. */
export const ASSET_PATHS = {
  mediapipeWasm: "mediapipe/wasm",
  poseModel: {
    full: "mediapipe/models/pose_landmarker_full.task",
    lite: "mediapipe/models/pose_landmarker_lite.task",
  },
  handLandmarker: "mediapipe/models/hand_landmarker.task",
  bodyWorker: "workers/body-action.worker.mjs",
  bodyModel: "models/body-actions-v1/body_action_lstm_v1.onnx",
  bodyMetadata: "models/body-actions-v1/body_action_lstm_v1.metadata.json",
  handWorker: "workers/hand-gesture.worker.mjs",
  handModel: "models/hand-gestures/hand_gesture_mlp_v2.1.onnx",
  handMetadata: "models/hand-gestures/hand_gesture_mlp_v2.1.metadata.json",
} as const;

export type AssetUrls = {
  /** Directory of the MediaPipe Tasks Vision WASM fileset (no trailing slash). */
  mediapipeWasm: string;
  poseModel: { full: string; lite: string };
  handLandmarker: string;
  bodyWorker: string;
  bodyModel: string;
  bodyMetadata: string;
  handWorker: string;
  handModel: string;
  handMetadata: string;
};

/**
 * Resolves every runtime asset to an absolute URL. `baseUrl` may be absolute (`https://…/`) or relative to the
 * document (`/motion-engine/`, `static/engine/`). Called at load time, never at import time.
 */
export function resolveAssetUrls(baseUrl: string = DEFAULT_ASSET_BASE_URL, documentBase?: string): AssetUrls {
  if (typeof baseUrl !== "string" || baseUrl.trim() === "") throw new TypeError("assets.baseUrl must be a non-empty string");
  const docBase = documentBase ?? (typeof document !== "undefined" ? document.baseURI : undefined);
  const withSlash = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  let base: URL;
  try {
    base = docBase ? new URL(withSlash, docBase) : new URL(withSlash);
  } catch {
    throw new TypeError(`assets.baseUrl "${baseUrl}" is not a valid URL (relative URLs need a document)`);
  }
  const url = (path: string) => new URL(path, base).href;
  return {
    mediapipeWasm: url(ASSET_PATHS.mediapipeWasm),
    poseModel: { full: url(ASSET_PATHS.poseModel.full), lite: url(ASSET_PATHS.poseModel.lite) },
    handLandmarker: url(ASSET_PATHS.handLandmarker),
    bodyWorker: url(ASSET_PATHS.bodyWorker),
    bodyModel: url(ASSET_PATHS.bodyModel),
    bodyMetadata: url(ASSET_PATHS.bodyMetadata),
    handWorker: url(ASSET_PATHS.handWorker),
    handModel: url(ASSET_PATHS.handModel),
    handMetadata: url(ASSET_PATHS.handMetadata),
  };
}
