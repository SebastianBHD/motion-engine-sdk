/**
 * Diagnostic event stream of the Body runtime (observer-only). Listeners receive copies/immutable values and can
 * never influence scheduling, preprocessing or inference; a throwing listener is isolated by the runtime.
 */
import type { CanonicalBodyFrame } from "@/perception/canonical/types";
import type { BodyMotionDiagnostics } from "@/perception/bodyActions/diagnostics/bodyMotion";
import type { RankedAction } from "@/perception/bodyActions/model/prediction";
import type { CanonicalBodyJoint } from "@/perception/canonical/canonicalBodySpec";
import type { TrackingMode } from "@/motion/trackingMode";
import type { BodyReadinessStatus, BodyRegion, ReadinessTransition } from "../runtime/bodyReadiness";
import type { BodyWindowIdentity } from "../runtime/windowSchedule";

/** Every path that can remove the last successful raw prediction. Nothing else may clear it. */
export const RAW_CLEAR_REASONS = [
  "session_reset", "camera_stopped", "tracking_stale", "body_unavailable", "raw_expired", "inference_failed", "observation_rejected",
] as const;
export type RawClearReason = typeof RAW_CLEAR_REASONS[number];

export type BodyWindowStatus =
  | "inferred" | "preprocessing_rejected" | "latest_timestep_missing" | "input_rejected" | "stale_result" | "inference_failed"
  | "blocked_tracking_mode" | "blocked_not_ready" | "blocked_incomplete_window";

/** Why the last raw prediction is no longer actionable (it is kept, labelled, for diagnostics). */
export type RawStaleReason = "body_not_ready" | "tracking_mode";

/** TrackingMode + readiness decision for one window (application gate; never alters the tensor). */
export type BodyGateDecision = {
  trackingMode: TrackingMode;
  /** Readiness as of the window's causal cutoff observation. */
  readiness: BodyReadinessStatus;
  missingJoints: CanonicalBodyJoint[];
  missingRegions: BodyRegion[];
  rootValid: boolean;
  /** Clean-history rule on this window's masks (null when the window is unusable). */
  windowClean: boolean | null;
  incompleteJoints: { joint: CanonicalBodyJoint; validSteps: number }[];
  rootSteps: number;
  allowed: boolean;
  blockedReason: "tracking_mode" | "body_not_ready" | "incomplete_window" | null;
};

/** One evaluated unique window (inferred or rejected) — everything needed to reproduce and judge it offline. */
export type BodyWindowRecord = {
  id: BodyWindowIdentity;
  anchorMs: number;
  /** Grid time of the first / last timestep relative to the session anchor. */
  startMs: number;
  endMs: number;
  /** Absolute timestamp of the newest observation included (the deterministic causal cutoff). */
  cutoffMs: number;
  /** Observations (retained, ≤ cutoff) the window was built from. */
  sampleCount: number;
  shape: readonly [1, 30, 64];
  /** FNV-1a of the encoded float32 [1,30,64] input; null if the window never reached encoding. */
  tensorHash: string | null;
  status: BodyWindowStatus;
  detail: string | null;
  usable: boolean;
  /** Timesteps with at least one valid joint. */
  validTimesteps: number;
  latestTimestepValid: boolean;
  rootTimesteps: number;
  normalization: { scale: number; scaleSampleCount: number; yawRad: number; yawEstimated: boolean };
  motion: BodyMotionDiagnostics | null;
  /** Runtime monotonic clock. */
  submittedAtMs: number | null;
  completedAtMs: number | null;
  logits: number[] | null;
  probabilities: number[] | null;
  top1: RankedAction | null;
  /** Accepted action AFTER this prediction (runtime policy; not a model output). */
  accepted: RankedAction | null;
  gate: BodyGateDecision;
};

export type BodyDiagnosticEvent =
  | { kind: "observation"; sessionId: string; anchorMs: number; frame: CanonicalBodyFrame; atMs: number }
  | { kind: "window"; record: BodyWindowRecord }
  | { kind: "raw_clear"; reason: RawClearReason; atMs: number; sessionId: string | null }
  | { kind: "session_reset"; atMs: number }
  | { kind: "tracking_mode"; mode: TrackingMode; atMs: number }
  | { kind: "readiness"; transition: ReadinessTransition; missingJoints: CanonicalBodyJoint[]; atMs: number };

export type BodyDiagnosticListener = (event: BodyDiagnosticEvent) => void;
