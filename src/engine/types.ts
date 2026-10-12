/**
 * PUBLIC engine contract: options, state, events. Owned by the SDK — no MediaPipe, ONNX Runtime or internal model
 * types appear here.
 */
import type { TrackingMode as InternalTrackingMode } from "@/motion/trackingMode";
import type { BodyActionLabel } from "@/perception/bodyActions/model/labels";
import type { HAND_GESTURES_V1_CLASSES } from "@/perception/handGestures/model/contract";
import type { Side, TrackingFrame } from "@/output/types";
import type { MotionEngineError } from "./errors";

export type { BodyActionLabel };

/** Hand gestures the normal API can report: the model's single-hand classes (derived from the frozen class table). */
export type HandGestureLabel = Extract<(typeof HAND_GESTURES_V1_CLASSES)[number], { kind: "singleHand" }>["name"];
/** Every class of the hand model, including `no_gesture` and the experimental two-hand classes (advanced output). */
export type HandGestureClassName = (typeof HAND_GESTURES_V1_CLASSES)[number]["name"];

/**
 * What the camera is used for. In V1 the mode decides which perception may run; tracking itself is identical in all
 * three (pose AND hands always run — pose improves left/right hand assignment).
 *  - fullBody:  Body Actions may run (once the whole body is visible and ready); hand gestures run.
 *  - upperBody: Body Actions off; hand gestures run.
 *  - handsOnly: Body Actions off; hand gestures run.
 */
export type TrackingMode = InternalTrackingMode;

/** Acceptance policy presets (how quickly a raw prediction becomes an accepted action / gesture). */
export type AcceptancePreset = "responsive" | "conservative";

export interface MotionEngineOptions {
  assets?: {
    /** URL where the app serves the copied assets (`npx motion-engine-sdk copy-assets <dir>`). Default "/motion-engine/". */
    baseUrl?: string;
  };
  /** Default "fullBody". Can be changed at runtime with setTrackingMode() without restarting the camera. */
  trackingMode?: TrackingMode;
  /** Semantic models to load. Tracking always runs. Default both true. */
  modules?: { bodyActions?: boolean; handGestures?: boolean };
  bodyActions?: { acceptance?: AcceptancePreset };
  handGestures?: { acceptance?: AcceptancePreset };
  performance?: {
    /** MediaPipe pose model. "lite" is faster and less accurate. Default "full". */
    poseModel?: "full" | "lite";
    /** Prefer the GPU delegate for MediaPipe (falls back to CPU automatically). Default true. */
    gpu?: boolean;
  };
  /** Adds raw prediction events (`bodyPrediction`, `handPrediction`) and inference diagnostics. Default false. */
  advanced?: boolean;
}

export type EngineState = "idle" | "loading" | "ready" | "starting" | "running" | "stopped" | "error" | "disposed";

/**
 * Per-module status:
 *  - disabled: not enabled in options
 *  - loading / ready / error: model lifecycle
 *  - inactive: loaded, but the current tracking mode does not run it (Body Actions outside fullBody)
 */
export type ModuleStatus = "disabled" | "loading" | "ready" | "inactive" | "error";
export interface ModuleStatuses { bodyActions: ModuleStatus; handGestures: ModuleStatus }

/**
 * Body Actions readiness (Body Actions V1 only runs on a complete, stable full-body view):
 *  notApplicable — module disabled or tracking mode is not fullBody · noBody — no body detected ·
 *  acquiring — full body visible, confirming · ready · partial — brief dropout, still ready · notReady — body incomplete
 */
export type BodyReadinessStatus = "notApplicable" | "noBody" | "acquiring" | "ready" | "partial" | "notReady";
export type BodyRegion = "head" | "shoulders" | "elbows" | "wrists" | "hips" | "knees" | "ankles" | "root";
export interface BodyReadiness { status: BodyReadinessStatus; missingRegions: BodyRegion[] }

export interface ActiveBodyAction {
  action: BodyActionLabel;
  /** Latest model probability of this action ∈ [0, 1]. */
  confidence: number;
  /** Engine clock (performance.now()) when the action was accepted. */
  startedAt: number;
}
export type BodyActionEndReason = "released" | "replaced" | "notReady" | "trackingModeChanged" | "stopped" | "error";
export interface BodyActionStartEvent extends ActiveBodyAction { type: "bodyActionStart" }
export interface BodyActionEndEvent extends ActiveBodyAction { type: "bodyActionEnd"; endedAt: number; durationMs: number; reason: BodyActionEndReason }

export interface ActiveHandGesture {
  hand: Side;
  gesture: HandGestureLabel;
  /** Latest model probability of this gesture ∈ [0, 1]. */
  confidence: number;
  /** Tracker id of the physical hand performing it. */
  trackId: number;
  startedAt: number;
}
export type HandGestureEndReason = "released" | "replaced" | "handLost" | "trackChanged" | "stopped" | "error";
export interface HandGestureStartEvent extends ActiveHandGesture { type: "handGestureStart" }
export interface HandGestureEndEvent extends ActiveHandGesture { type: "handGestureEnd"; endedAt: number; durationMs: number; reason: HandGestureEndReason }

/** One class probability of a raw model output. */
export interface ClassProbability<L extends string> { label: L; probability: number }

/** advanced: raw Body Actions V1 output of one inference (before the acceptance policy). */
export interface BodyPredictionEvent {
  type: "bodyPrediction";
  /** All 17 classes, sorted by probability. */
  probabilities: ClassProbability<BodyActionLabel>[];
  /** The accepted action after this inference (null = none). */
  accepted: BodyActionLabel | null;
  readiness: BodyReadiness;
  timings: { inferenceMs: number; roundTripMs: number; inputAgeMs: number };
}

/** advanced: raw Hand Gestures V2 output of one inference cycle (one tracking frame). */
export interface HandPredictionEvent {
  type: "handPrediction";
  /** Per anatomical hand: the single-hand hypothesis (all 17 classes, sorted). */
  left: { trackId: number; probabilities: ClassProbability<HandGestureClassName>[] } | null;
  right: { trackId: number; probabilities: ClassProbability<HandGestureClassName>[] } | null;
  /**
   * EXPERIMENTAL / RAW: the two-hand hypothesis (both hands as one input). Known issue: it is closed-set and tends to
   * classify arbitrary two-hand poses as a two-hand gesture. Never turned into gesture events.
   */
  pair: { experimental: true; probabilities: ClassProbability<HandGestureClassName>[] } | null;
  timings: { inferenceMs: number; totalMs: number };
}

export interface StateChangeEvent { type: "state"; state: EngineState; previous: EngineState }
export interface TrackingModeEvent { type: "trackingMode"; mode: TrackingMode; previous: TrackingMode }
export interface ModulesEvent { type: "modules"; modules: ModuleStatuses }
export interface BodyReadinessEvent extends BodyReadiness { type: "bodyReadiness" }

export interface MotionEngineEvents {
  state: StateChangeEvent;
  error: MotionEngineError;
  /** Every processed video frame (~ camera frame rate). */
  tracking: TrackingFrame;
  modules: ModulesEvent;
  trackingMode: TrackingModeEvent;
  bodyReadiness: BodyReadinessEvent;
  bodyActionStart: BodyActionStartEvent;
  bodyActionEnd: BodyActionEndEvent;
  handGestureStart: HandGestureStartEvent;
  handGestureEnd: HandGestureEndEvent;
  /** Only with `advanced: true`. */
  bodyPrediction: BodyPredictionEvent;
  /** Only with `advanced: true`. */
  handPrediction: HandPredictionEvent;
}
export type MotionEngineEventName = keyof MotionEngineEvents;

export interface WebcamOptions {
  deviceId?: string;
  /** Ignored when deviceId is set. Default "user". */
  facingMode?: "user" | "environment";
  /** Ideal capture size and rate. Defaults 1280 × 720 @ 30 fps. */
  width?: number;
  height?: number;
  frameRate?: number;
  /** Use this <video> element for the stream (e.g. your own preview). Default: an internal element (not in the DOM). */
  video?: HTMLVideoElement;
}

export interface SourceInfo {
  kind: "webcam" | "video";
  width: number;
  height: number;
  /** Webcam only. */
  deviceId: string | null;
  label: string | null;
  frameRate: number | null;
}

export interface CameraDevice { deviceId: string; label: string; groupId: string }
