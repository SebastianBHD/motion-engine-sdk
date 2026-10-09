/** SDK-owned errors. Consumers switch on `code`; `cause` keeps the underlying error for debugging. */

export type MotionEngineErrorCode =
  // camera
  | "insecure-context"
  | "camera-unsupported"
  | "camera-permission-denied"
  | "camera-not-found"
  | "camera-busy"
  | "camera-failed"
  // source
  | "video-not-ready"
  | "video-unusable"
  // assets
  | "asset-load-failed"
  | "model-integrity-failed"
  // runtime
  | "tracker-init-failed"
  | "tracking-failed"
  | "model-load-failed"
  | "inference-failed"
  | "invalid-option"
  | "invalid-state"
  | "engine-disposed";

export class MotionEngineError extends Error {
  override readonly name = "MotionEngineError";
  constructor(
    readonly code: MotionEngineErrorCode,
    message: string,
    /** Which part failed: the whole engine or one semantic module (the others keep running). */
    readonly scope: "engine" | "bodyActions" | "handGestures" = "engine",
    options?: { cause?: unknown },
  ) {
    super(message, options);
  }
}

export const isMotionEngineError = (value: unknown): value is MotionEngineError => value instanceof MotionEngineError;

const text = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Model / worker / metadata failures → SDK error (integrity and asset failures get their own codes). */
export function modelError(scope: "bodyActions" | "handGestures", error: unknown, phase: "load" | "inference"): MotionEngineError {
  const message = text(error);
  const model = scope === "bodyActions" ? "Body Actions" : "Hand Gestures";
  if (/hash differs|SHA-256 differs/i.test(message)) {
    return new MotionEngineError("model-integrity-failed", `${model} model file does not match its metadata (wrong or corrupted asset).`, scope, { cause: error });
  }
  if (/fetch failed|HTTP \d{3}|Failed to fetch|NetworkError|Load failed/i.test(message)) {
    return new MotionEngineError("asset-load-failed", `${model} assets could not be loaded (${message}). Are the assets served at assets.baseUrl?`, scope, { cause: error });
  }
  return phase === "load"
    ? new MotionEngineError("model-load-failed", `${model} model failed to load: ${message}`, scope, { cause: error })
    : new MotionEngineError("inference-failed", `${model} inference failed: ${message}`, scope, { cause: error });
}
