/**
 * motion-engine-sdk — framework-agnostic browser motion interaction engine.
 *
 *   const engine = createMotionEngine();
 *   engine.on("handGestureStart", (e) => …);
 *   await engine.startWebcam();
 *
 * Everything exported here is the public, SDK-owned contract. Nothing from MediaPipe or ONNX Runtime is exposed.
 */
import { BODY_ACTIONS_V1_LABELS } from "./perception/bodyActions/model/labels";
import { HAND_GESTURES_V1_CLASSES } from "./perception/handGestures/model/contract";
import type { HandGestureLabel, TrackingMode } from "./engine/types";

export { createMotionEngine, listCameras, MotionEngine } from "./engine/MotionEngine";
export { MotionEngineError, isMotionEngineError, type MotionEngineErrorCode } from "./engine/errors";
export { DEFAULT_ASSET_BASE_URL } from "./engine/assets";
export { imageToViewport, imageToElement, type Viewport, type ObjectFit } from "./output/viewport";
export { BODY_JOINTS, HAND_JOINTS } from "./output/types";

export type {
  Vec2, Vec3, Side, BodyJointName, HandJointName, PointVelocity, TrackedPoint, TrackedBody, TrackedHand,
  HandWorldPlacement, PalmInfo, TrackingFrame,
} from "./output/types";
export type {
  MotionEngineOptions, TrackingMode, AcceptancePreset, EngineState, ModuleStatus, ModuleStatuses,
  BodyActionLabel, HandGestureLabel, HandGestureClassName, BodyReadiness, BodyReadinessStatus, BodyRegion,
  ActiveBodyAction, ActiveHandGesture, BodyActionEndReason, HandGestureEndReason,
  BodyActionStartEvent, BodyActionEndEvent, HandGestureStartEvent, HandGestureEndEvent,
  BodyPredictionEvent, HandPredictionEvent, ClassProbability, StateChangeEvent, TrackingModeEvent, ModulesEvent,
  BodyReadinessEvent, MotionEngineEvents, MotionEngineEventName, WebcamOptions, SourceInfo, CameraDevice,
} from "./engine/types";

/** The three tracking modes. */
export const TRACKING_MODES: readonly TrackingMode[] = Object.freeze(["fullBody", "upperBody", "handsOnly"]);
/** Every Body Actions V1 action, in model order. */
export const BODY_ACTIONS = BODY_ACTIONS_V1_LABELS;
/** Every hand gesture the normal API can report (single-hand classes of the Hand Gestures 17-class contract). */
export const HAND_GESTURES: readonly HandGestureLabel[] = Object.freeze(
  HAND_GESTURES_V1_CLASSES.filter((c) => c.kind === "singleHand").map((c) => c.name as HandGestureLabel),
);
