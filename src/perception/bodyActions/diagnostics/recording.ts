/**
 * Body diagnostic recording format (v1) — ML-relevant data only, never video.
 *
 * A recording stores the CanonicalBody frames the runtime consumed (plus the retained pre-roll so every window
 * evaluated during the recording can be rebuilt), and one record per evaluated window (identity, causal cutoff,
 * tensor hash, validity, motion, logits, probabilities, accepted action). Rebuilding a window from `sessions` with
 * the frozen preprocessing (TS or the Python port) and encoding it must reproduce `tensorHash` exactly.
 *
 * Numbers are written by JSON.stringify (shortest round-trip float64), so timestamps and coordinates survive
 * TS → JSON → TS/Python bit-exactly. Labels are diagnostic ground truth only; they never change the model contract.
 */
import { BODY_ACTION_SPEC } from "@/perception/bodyActions/model/contract";
import { CANONICAL_BODY_JOINTS, CANONICAL_BODY_JOINT_COUNT } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame, CanonicalPoint } from "@/perception/canonical/types";
import { CANONICAL_RATE_HZ, MAX_INTERPOLATION_GAP_MS } from "@/perception/constants";
import { ML_CONTRACT_VERSIONS } from "@/perception/versions";
import type { DecisionSettings } from "@/perception/bodyActions/model/decision";
import type { BodyRuntimeCounters } from "../runtime/BodyActionRuntime";
import type { BodyWindowRecord, RawClearReason } from "./diagnosticEvents";
import type { TrackingMode } from "@/motion/trackingMode";
import type { CanonicalBodyJoint } from "@/perception/canonical/canonicalBodySpec";
import type { BodyReadinessStatus, ReadinessTransition } from "../runtime/bodyReadiness";

export const BODY_RECORDING_FORMAT = "motion-puppet/body-diagnostic-recording";
/**
 * v2 added mode, readiness transitions and the per-window gate decision; v3 names the mode TrackingMode (the single
 * app-wide mode). v1/v2 files remain readable: parseBodyRecording upgrades them (see upgradeLegacyRecording).
 */
export const BODY_RECORDING_VERSION = 3;

export const BODY_DIAGNOSTIC_LABELS = {
  negative: ["idle_standing", "idle_sitting", "idle_hands_visible", "idle_partial_body"],
  known: ["stand", "sit", "clap", "wave", "jump", "hop", "point", "kick", "salute", "palms_together", "stagger_intentional"],
  ood: ["walking", "random_movement", "unknown"],
} as const;
export type BodyLabelGroup = keyof typeof BODY_DIAGNOSTIC_LABELS | "custom";
/** Diagnostic label → the Body V1 output label it is expected to produce (known actions only). */
export const EXPECTED_MODEL_LABEL: Readonly<Record<string, string>> = {
  stand: "stand up", sit: "sit down", clap: "clapping", wave: "hand waving", jump: "jump up", hop: "hopping",
  point: "point to something", kick: "kicking something", salute: "salute", palms_together: "put palms together",
  stagger_intentional: "staggering",
};
export const labelGroup = (label: string): BodyLabelGroup =>
  (Object.entries(BODY_DIAGNOSTIC_LABELS) as [BodyLabelGroup, readonly string[]][]).find(([, ls]) => ls.includes(label))?.[0] ?? "custom";
export const normalizeLabel = (label: string) => label.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");

/** One CanonicalBody frame: j = 15 × [x, y, z, confidence, valid 0/1] in CANONICAL_BODY_JOINTS order; tr likewise. */
export type CompactBodyFrame = { t: number; rej: string | null; j: number[]; tr: number[] };
export type BodyRecordingSession = { sessionId: string; anchorMs: number; frames: CompactBodyFrame[] };

export type BodyDiagnosticRecording = {
  format: typeof BODY_RECORDING_FORMAT;
  version: typeof BODY_RECORDING_VERSION;
  label: string;
  labelGroup: BodyLabelGroup;
  expectedModelLabel: string | null;
  notes: string;
  createdAt: string;
  /** Runtime monotonic clock. */
  startedAtMs: number;
  stoppedAtMs: number;
  truncated: boolean;
  contract: {
    canonicalRateHz: number; T: number; stride: number; featureCount: number; maxInterpolationGapMs: number;
    bodySchemaVersion: number; preprocessingVersion: number; jointOrder: readonly string[];
    windowRule: "causal: frames with timestamp ≤ first observation at/after the end grid time";
  };
  model: { modelId: string; modelVersion: string; modelHash: string; outputLabels: string[] } | null;
  runtime: { windowStep: number; inferenceHz: number; decisionSettings: DecisionSettings };
  /** TrackingMode and readiness when recording started. */
  trackingMode: TrackingMode;
  readinessAtStart: BodyReadinessStatus;
  readinessPolicy: { requiredJoints: readonly CanonicalBodyJoint[]; requiresRoot: boolean; enterMs: number; exitMs: number; cleanWindow: "every joint and root mask = 1 over all 30 timesteps" };
  trackingModeChanges: { mode: TrackingMode; atMs: number }[];
  readinessTransitions: { transition: ReadinessTransition; missingJoints: CanonicalBodyJoint[]; atMs: number }[];
  sessions: BodyRecordingSession[];
  windows: BodyWindowRecord[];
  rawClears: { reason: RawClearReason; atMs: number; sessionId: string | null }[];
  /** Runtime counters at start / stop (cumulative; subtract for this recording). */
  counters: { start: BodyRuntimeCounters; stop: BodyRuntimeCounters };
};

export const recordingContract = (): BodyDiagnosticRecording["contract"] => ({
  canonicalRateHz: CANONICAL_RATE_HZ, T: BODY_ACTION_SPEC.length, stride: BODY_ACTION_SPEC.stride, featureCount: 64,
  maxInterpolationGapMs: MAX_INTERPOLATION_GAP_MS, bodySchemaVersion: ML_CONTRACT_VERSIONS.bodySchemaVersion,
  preprocessingVersion: ML_CONTRACT_VERSIONS.preprocessingVersion, jointOrder: CANONICAL_BODY_JOINTS,
  windowRule: "causal: frames with timestamp ≤ first observation at/after the end grid time",
});

const packPoint = (p: CanonicalPoint) => [p.position.x, p.position.y, p.position.z, p.confidence, p.valid ? 1 : 0];
const unpackPoint = (a: number[], o: number): CanonicalPoint => ({ position: { x: a[o], y: a[o + 1], z: a[o + 2] }, confidence: a[o + 3], valid: a[o + 4] === 1 });

export function compactBodyFrame(frame: CanonicalBodyFrame): CompactBodyFrame {
  return { t: frame.timestampMs, rej: frame.rejectedReason, j: frame.joints.flatMap(packPoint), tr: packPoint(frame.translation) };
}
export function expandBodyFrame(frame: CompactBodyFrame, sequenceId: string): CanonicalBodyFrame {
  if (frame.j.length !== CANONICAL_BODY_JOINT_COUNT * 5 || frame.tr.length !== 5) throw new Error("Invalid compact body frame");
  return {
    timestampMs: frame.t, sequenceId,
    joints: Array.from({ length: CANONICAL_BODY_JOINT_COUNT }, (_, j) => unpackPoint(frame.j, j * 5)),
    translation: unpackPoint(frame.tr, 0),
    rejectedReason: frame.rej as CanonicalBodyFrame["rejectedReason"],
  };
}

export function parseBodyRecording(value: unknown): BodyDiagnosticRecording {
  const r = value as { format?: unknown; version?: unknown; sessions?: unknown; windows?: unknown };
  if (!r || r.format !== BODY_RECORDING_FORMAT || ![1, 2, BODY_RECORDING_VERSION].includes(r.version as number) || !Array.isArray(r.sessions) || !Array.isArray(r.windows)) {
    throw new Error("Not a v1–v3 body diagnostic recording");
  }
  return r.version === BODY_RECORDING_VERSION ? (r as BodyDiagnosticRecording) : upgradeLegacyRecording(r as Record<string, unknown>);
}

/**
 * Legacy compatibility (read-only): v2 called the mode "captureMode" (same three values) and window status
 * "blocked_capture_mode"; v1 had no mode at all (it predates the gate: everything ran as Full Body, ungated).
 */
function upgradeLegacyRecording(r: Record<string, unknown>): BodyDiagnosticRecording {
  const { captureMode, captureModeChanges, ...rest } = r as Record<string, unknown> & { captureMode?: TrackingMode; captureModeChanges?: { mode: TrackingMode; atMs: number }[] };
  const windows = (r.windows as (BodyWindowRecord & { gate?: Record<string, unknown> })[]).map(w => {
    const { captureMode: wm, ...gate } = (w.gate ?? {}) as Record<string, unknown>;
    return {
      ...w,
      status: (w.status as string) === "blocked_capture_mode" ? "blocked_tracking_mode" : w.status,
      gate: w.gate ? { ...gate, trackingMode: wm, blockedReason: gate.blockedReason === "capture_mode" ? "tracking_mode" : gate.blockedReason } as BodyWindowRecord["gate"] : (null as unknown as BodyWindowRecord["gate"]),
    };
  });
  return { ...rest, version: BODY_RECORDING_VERSION, trackingMode: captureMode ?? "fullBody", trackingModeChanges: captureModeChanges ?? [], windows } as BodyDiagnosticRecording;
}

export const recordingFileName = (r: Pick<BodyDiagnosticRecording, "label" | "createdAt">) =>
  `body-diag_${r.label}_${r.createdAt.replace(/[:.]/g, "-")}.json`;
