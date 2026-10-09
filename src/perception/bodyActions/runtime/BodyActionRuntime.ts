import type { MotionObservation } from "@/motion/types";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import type { CanonicalBodyFrame } from "@/perception/canonical/types";
import { CanonicalObservationBuffer } from "@/perception/adapters/CanonicalObservationBuffer";
import { BODY_ACTION_SPEC } from "@/perception/bodyActions/model/contract";
import { parseBodyActionMetadata, type BodyActionMetadata } from "@/perception/bodyActions/model/metadata";
import { encodeBodyActionInput } from "@/perception/bodyActions/model/features";
import { summarizeBodyWindow, type BodyWindowDiagnostics } from "@/perception/bodyActions/model/windowDiagnostics";
import { rawPrediction, type RankedAction, type RawPrediction } from "@/perception/bodyActions/model/prediction";
import { decide, DEFAULT_DECISION_SETTINGS, emptyDecision, validateDecisionSettings, type DecisionDiagnostics, type DecisionSettings, type DecisionState } from "@/perception/bodyActions/model/decision";
import { bodyMotionDiagnostics, type BodyMotionDiagnostics } from "@/perception/bodyActions/diagnostics/bodyMotion";
import { fnv1aFloat32 } from "@/perception/bodyActions/diagnostics/tensorHash";
import { loadBodyActionMetadata, OnnxBodyActionBackend, type BodyActionBackend } from "./OnnxBodyActionBackend";
import { snapshotBodySource, type BodySourceDiagnostics } from "./sourceDiagnostics";
import { RAW_CLEAR_REASONS, type BodyDiagnosticEvent, type BodyDiagnosticListener, type BodyGateDecision, type BodyWindowRecord, type BodyWindowStatus, type RawClearReason, type RawStaleReason } from "../diagnostics/diagnosticEvents";
import { BODY_ACTION_V1_CAPABILITY, modelEnabledIn } from "../../../runtime/capabilities";
import { TrackingModeStore } from "../../../runtime/TrackingModeStore";
import { TRACKING_MODE_LABEL, type TrackingMode } from "@/motion/trackingMode";
import { BodyReadinessGate, fullBodyWindowCoverage, type BodyReadinessState, type BodyReadinessStatus, type ReadinessTransition } from "./bodyReadiness";
import { FIRST_FULL_WINDOW_END, hzForWindowStep, isTargetEnd, latestAvailableEnd, latestTargetEnd, WINDOW_GRID_STEP, windowIdentity, windowStepForHz, type BodyWindowIdentity } from "./windowSchedule";

export const PREDICTION_HISTORY_LIMIT = 120;
/** Default cadence: every unique window (k = 1 → 15 Hz, the contract's maximum). */
export const BODY_WINDOW_STEP_DEFAULT = 1;
export const BODY_INFERENCE_HZ_RANGE = [1, 15] as const;
/** No observation for this long → tracking is stale (clears raw). */
export const TRACKING_STALE_MS = 1000;
/** No observation with any valid body joint for this long → body tracking unavailable (clears raw). */
export const BODY_UNAVAILABLE_CLEAR_MS = 500;
/** Results arriving later than this after submission are discarded (they do NOT clear the previous raw). */
export const MAX_RESULT_AGE_MS = 1000;
/** Explicit raw-prediction stale timeout: no newer successful inference for this long → clear. */
export const rawStaleAfterMs = (windowStep: number) => Math.max(1000, 2.5 * 1000 / hzForWindowStep(windowStep));

/** Timing of the latest completed inference (latency decomposition for the inspector). */
export type BodyInferenceTimings = {
  /** Window build (resample + Preprocessing V1) + 64-feature encoding, main thread. */
  encodeMs: number;
  /** postMessage → result (includes ONNX). */
  roundTripMs: number;
  /** session.run inside the worker. */
  inferenceMs: number;
  /** Newest observation that entered this window → raw prediction available. */
  inputAgeMs: number;
};
/** Captured inference diagnostics, independent of the accepted-action transition history. */
export type PredictionHistoryEntry = {
  id: number;
  sessionId: string;
  window: BodyWindowIdentity;
  /** Window end (grid time) relative to its camera session (same timestamp as RawPrediction). */
  timestampMs: number;
  tensorHash: string;
  top5: RankedAction[]; // first entry is raw Top-1, regardless of acceptance
  detected: RankedAction | null;
  decisionDiagnostics: DecisionDiagnostics;
  modelInput: BodyWindowDiagnostics;
  motion: BodyMotionDiagnostics;
  /** Latest source observation at inference submission; not resampled window visibility. */
  sourceSnapshot: BodySourceDiagnostics | null;
  fillCount: number;
  validTimesteps: boolean[];
  rootTimesteps: number;
  latestObservation: string;
  latencyMs: number;
};

export type BodyRuntimeCounters = {
  schedulerTicks: number;
  /** Distinct (sessionId, end) windows that became available on the 15 Hz phase. */
  uniqueWindowsAvailable: number;
  windowsSubmitted: number;
  /** Ticks with no new cadence window since the last submission (polling faster than the grid). */
  duplicateWindowsSkipped: number;
  /** Available windows that are not cadence targets (every k-th window only). */
  rateLimited: number;
  /** Cadence targets replaced by a newer target before they could be submitted (slow polling / busy worker). */
  supersededWindows: number;
  busySkipped: number;
  preprocessingRejected: number;
  /** Windows whose newest model timestep has no valid joint. */
  trackingInvalid: number;
  inputRejected: number;
  successfulInferences: number;
  staleResultsDiscarded: number;
  inferenceFailures: number;
  rawPredictionUpdates: number;
  rawPredictionClears: number;
  rawClearsByReason: Record<RawClearReason, number>;
  /** Windows NOT submitted by the tracking-mode / readiness gate (never reach ONNX). */
  blockedTrackingMode: number;
  blockedNotReady: number;
  blockedIncompleteWindow: number;
  /** READY → NOT READY transitions (persistent loss; accepted action deactivated). */
  readinessLosses: number;
};
const zeroCounters = (): BodyRuntimeCounters => ({
  schedulerTicks: 0, uniqueWindowsAvailable: 0, windowsSubmitted: 0, duplicateWindowsSkipped: 0, rateLimited: 0, supersededWindows: 0,
  busySkipped: 0, preprocessingRejected: 0, trackingInvalid: 0, inputRejected: 0, successfulInferences: 0, staleResultsDiscarded: 0,
  inferenceFailures: 0, rawPredictionUpdates: 0, rawPredictionClears: 0,
  blockedTrackingMode: 0, blockedNotReady: 0, blockedIncompleteWindow: 0, readinessLosses: 0,
  rawClearsByReason: Object.fromEntries(RAW_CLEAR_REASONS.map(r => [r, 0])) as Record<RawClearReason, number>,
});
/** End grid indices of the current session (null = none yet). */
export type BodyWindowProgress = { latestAvailable: number | null; latestSubmitted: number | null; latestCompleted: number | null; latestDisplayed: number | null };
const noWindows = (): BodyWindowProgress => ({ latestAvailable: null, latestSubmitted: null, latestCompleted: null, latestDisplayed: null });

export type ActionSnapshot = {
  modelStatus: "idle" | "loading" | "ready" | "error";
  metadata: BodyActionMetadata | null; error: string | null;
  /** CURRENT INPUT status (why there is / is not a new window right now). Never implies the raw prediction is gone. */
  inputStatus: string; latestObservation: string;
  fillCount: number; validTimesteps: boolean[]; rootTimesteps: number;
  /** LAST SUCCESSFUL raw prediction; cleared only by a RawClearReason. */
  raw: RawPrediction | null;
  rawWindow: BodyWindowIdentity | null;
  /** Runtime clock when `raw` arrived (raw prediction age). */
  rawReceivedAt: number | null;
  lastRawClear: { reason: RawClearReason; atMs: number } | null;
  /** Set when `raw` is kept only as LAST RAW (diagnostic, NOT actionable): readiness lost or tracking mode changed. */
  rawStale: { reason: RawStaleReason; atMs: number } | null;
  /** Body Readiness Gate state (status "disabled" when the TrackingMode does not run Body Actions V1). */
  readiness: BodyReadinessState;
  /** Newest source image-bounds check (wrists/knees/ankles) — UI hint only, never part of the gate. */
  bodySource: BodySourceDiagnostics | null;
  decision: DecisionState; settings: DecisionSettings;
  /** Effective cadence = 15 / windowStep Hz. */
  inferenceHz: number;
  windowStep: number;
  latencyMs: number | null; meanLatencyMs: number | null;
  timings: BodyInferenceTimings | null;
  /** Completed inferences per second (last 2 s). */
  actualHz: number;
  /** Tracking observations pushed per second (last 2 s). */
  observationHz: number;
  completed: number; inFlight: boolean; sessionElapsedMs: number;
  windows: BodyWindowProgress;
  counters: BodyRuntimeCounters;
  /** Latest evaluated window (inferred OR rejected). */
  lastWindow: BodyWindowRecord | null;
  predictionHistory: PredictionHistoryEntry[];
  predictionHistoryPaused: boolean;
};
const initial = (): ActionSnapshot => ({ modelStatus: "idle", metadata: null, error: null,
  inputStatus: "Waiting for camera", latestObservation: "none", fillCount: 0, validTimesteps: [], rootTimesteps: 0,
  raw: null, rawWindow: null, rawReceivedAt: null, lastRawClear: null, rawStale: null,
  readiness: { ...new BodyReadinessGate().snapshot(), status: "disabled" }, bodySource: null,
  decision: emptyDecision(), settings: { ...DEFAULT_DECISION_SETTINGS },
  inferenceHz: hzForWindowStep(BODY_WINDOW_STEP_DEFAULT), windowStep: BODY_WINDOW_STEP_DEFAULT,
  timings: null, actualHz: 0, observationHz: 0,
  latencyMs: null, meanLatencyMs: null, completed: 0, inFlight: false, sessionElapsedMs: 0,
  windows: noWindows(), counters: zeroCounters(), lastWindow: null,
  predictionHistory: [], predictionHistoryPaused: false });

/**
 * Observer only. push() canonicalizes observations; tick() is a poll that may submit AT MOST the newest unique
 * cadence window. Window content is a pure function of (observation stream, end grid index) — see
 * CanonicalObservationBuffer.causalBodyWindow — so the polling period never changes model input.
 *
 * TrackingMode (read from the authoritative TrackingModeStore, never copied) + Body Readiness Gate sit BEFORE submission: a window reaches ONNX only in Full Body mode, when the
 * readiness (as of the window's causal cutoff observation) is READY / TEMPORARILY_PARTIAL, and when the window itself
 * is a clean full-body window (every joint and root mask = 1). Blocked windows are still built and recorded.
 *
 * RAW invariant: the last successful raw prediction stays until a newer success replaces it or one of
 * RAW_CLEAR_REASONS happens. Readiness loss / tracking-mode change keep it as LAST RAW, marked `rawStale`. Ticks without a new window, duplicate windows, cadence skips, a busy worker,
 * rejected windows and discarded stale results only change INPUT / INFERENCE status.
 */
export class BodyActionRuntime {
  private state = initial();
  private buffer = new CanonicalObservationBuffer();
  private listeners = new Set<() => void>();
  private diagnostics = new Set<BodyDiagnosticListener>();
  private backend: BodyActionBackend | null = null;
  private generation = 0;
  private inputGeneration = 0;
  private lastObservationAt = -Infinity;
  private lastValidBodyAt = -Infinity;
  private lastAvailableEnd = -1;
  private lastSubmittedEnd = -1;
  private busy = false;
  private stale = false;
  private latestSource: BodySourceDiagnostics | null = null;
  private completions: number[] = [];
  private observations: number[] = [];
  private counters = zeroCounters();
  private gate = new BodyReadinessGate();
  /** Readiness after each observation (stream time), so a window is judged by readiness AS OF its cutoff. */
  private gateHistory: { t: number; status: BodyReadinessStatus }[] = [];
  constructor(
    private readonly backendFactory: () => BodyActionBackend = () => new OnnxBodyActionBackend(),
    private readonly loadMetadata: () => Promise<unknown> = loadBodyActionMetadata,
    private readonly now: () => number = () => performance.now(),
    /** The single authoritative TrackingMode. The runtime reacts to changes; it never stores its own copy. */
    readonly trackingMode: TrackingModeStore = new TrackingModeStore(),
  ) {
    this.trackingMode.subscribe(mode => this.onTrackingMode(mode));
    this.state = { ...this.state, readiness: this.readinessSnapshot() };
  }
  private get bodyEnabled(): boolean { return modelEnabledIn(BODY_ACTION_V1_CAPABILITY, this.trackingMode.current); }
  /** Gate snapshot, reported as "disabled" when the TrackingMode does not run Body Actions V1. */
  private readinessSnapshot(): BodyReadinessState {
    const r = this.gate.snapshot();
    return this.bodyEnabled ? r : { ...r, status: "disabled" };
  }
  getSnapshot = (): ActionSnapshot => this.state;
  subscribe = (listener: () => void): (() => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  /** Diagnostic observers (recorder). They cannot affect inference; exceptions are swallowed. */
  addDiagnosticListener(listener: BodyDiagnosticListener): () => void {
    this.diagnostics.add(listener);
    return () => { this.diagnostics.delete(listener); };
  }
  /** Retained canonical history of the current session, so a recording can reproduce windows that started before it. */
  diagnosticPreroll(): { sessionId: string; anchorMs: number; frames: CanonicalBodyFrame[] } | null {
    const s = this.buffer.session;
    return s ? { sessionId: s.sequenceId, anchorMs: s.anchorMs, frames: this.buffer.bodyFrames() } : null;
  }
  private emit(event: BodyDiagnosticEvent) {
    for (const listener of this.diagnostics) { try { listener(event); } catch { /* diagnostics never break inference */ } }
  }
  private publish(patch: Partial<ActionSnapshot>) {
    this.state = { ...this.state, ...patch, counters: { ...this.counters, rawClearsByReason: { ...this.counters.rawClearsByReason } } };
    this.listeners.forEach(listener => listener());
  }
  async initialize() {
    if (this.state.modelStatus === "loading" || this.state.modelStatus === "ready") return;
    const generation = ++this.generation;
    this.publish({ modelStatus: "loading", error: null });
    let backend: BodyActionBackend | null = null;
    try {
      const metadata = parseBodyActionMetadata(await this.loadMetadata());
      if (generation !== this.generation) return;
      this.publish({ metadata });
      backend = this.backendFactory();
      this.backend = backend;
      await backend.initialize(metadata);
      if (generation !== this.generation) { backend.dispose(); return; }
      this.publish({ metadata, modelStatus: "ready", error: null });
    } catch (error) {
      backend?.dispose();
      if (generation === this.generation) {
        this.backend = null;
        this.publish({ modelStatus: "error", error: String(error) });
      }
    }
  }
  push(observation: MotionObservation, source?: RawTrackingFrame) {
    try {
      if (!Number.isFinite(observation.timestamp)) throw new Error("Invalid observation timestamp");
      if (this.buffer.session?.sequenceId !== observation.sessionId) this.resetInput();
      this.stale = false;
      this.buffer.push(observation);
      // Optional diagnostics only: never feed image positions into canonical preprocessing or inference.
      this.latestSource = source?.sessionId === observation.sessionId && source.timestamp === observation.timestamp
        ? snapshotBodySource(source) : null;
      const at = this.now();
      this.lastObservationAt = at;
      const frame = this.buffer.latest().body;
      if (frame?.joints.some(j => j.valid)) this.lastValidBodyAt = at;
      if (frame) {
        const transition = this.gate.update(frame);
        this.gateHistory.push({ t: frame.timestampMs, status: this.gate.current });
        const keepFrom = frame.timestampMs - this.buffer.retentionMs;
        if (this.gateHistory[0].t < keepFrom) this.gateHistory = this.gateHistory.filter(g => g.t >= keepFrom);
        if (transition) this.onReadiness(transition);
      }
      this.observations.push(at);
      if (this.observations.length > 128) this.observations.splice(0, this.observations.length - 128);
      const session = this.buffer.session;
      if (this.diagnostics.size && frame && session) this.emit({ kind: "observation", sessionId: session.sequenceId, anchorMs: session.anchorMs, frame, atMs: at });
    } catch (error) { this.clearRaw("observation_rejected", `Observation rejected: ${String(error)}`); }
  }
  resetInput() {
    this.clearRaw("session_reset", "Waiting for camera");
    this.inputGeneration++;
    this.buffer.clear();
    this.gate.reset();
    this.gateHistory = [];
    this.latestSource = null;
    this.lastAvailableEnd = -1;
    this.lastSubmittedEnd = -1;
    this.lastObservationAt = -Infinity;
    this.lastValidBodyAt = -Infinity;
    this.stale = false;
    this.completions = [];
    this.observations = [];
    this.emit({ kind: "session_reset", atMs: this.now() });
    this.publish({ raw: null, rawWindow: null, rawReceivedAt: null, actualHz: 0, observationHz: 0,
      decision: emptyDecision({ atMs: this.now(), reason: "session_reset" }), fillCount: 0, validTimesteps: [], rootTimesteps: 0,
      inputStatus: "Waiting for camera", latestObservation: "none", sessionElapsedMs: 0, windows: noWindows(), lastWindow: null,
      rawStale: null, readiness: this.readinessSnapshot() });
  }
  /**
   * TrackingMode changed (store subscription). Only Body Action state that logically depends on it is reset: accepted
   * action deactivated, raw kept as LAST RAW, readiness re-acquired from scratch (readiness history dropped, so no
   * window judged under the previous mode can pass). Camera, temporal buffer and the Hand runtime are untouched.
   */
  private onTrackingMode(mode: TrackingMode) {
    const before = this.state.readiness.status;
    this.gateHistory = [];
    const restarted = this.gate.restartAcquisition();
    const readiness = this.readinessSnapshot();
    this.emit({ kind: "tracking_mode", mode, atMs: this.now() });
    if (before !== readiness.status) this.emit({ kind: "readiness", transition: { from: before, to: readiness.status, atMs: restarted.atMs }, missingJoints: readiness.missingJoints, atMs: this.now() });
    this.deactivate("tracking_mode", this.bodyEnabled ? "Acquiring full body" : `Body Actions off — ${TRACKING_MODE_LABEL[mode]} mode (V1 requires Full Body)`);
  }
  private onReadiness(transition: ReadinessTransition) {
    if (!this.bodyEnabled) return; // the gate keeps tracking evidence, but there is nothing to act on
    const readiness = this.readinessSnapshot();
    this.emit({ kind: "readiness", transition, missingJoints: readiness.missingJoints, atMs: this.now() });
    if (transition.to === "not_ready" && (transition.from === "temporarily_partial" || transition.from === "ready")) {
      this.counters.readinessLosses++;
      this.deactivate("body_not_ready", "Body not ready — inference paused");
    } else this.publish({ readiness });
  }
  /** Stop acting on Body output: drop in-flight results, release the accepted action, label raw as LAST RAW. */
  private deactivate(reason: RawStaleReason, inputStatus: string, patch: Partial<ActionSnapshot> = {}) {
    const now = this.now();
    this.inputGeneration++;
    this.publish({ ...patch, inputStatus, readiness: this.readinessSnapshot(),
      rawStale: this.state.raw ? { reason, atMs: now } : null,
      decision: decide(this.state.decision, null, now, this.state.settings, reason) });
  }
  private readinessAt(t: number): BodyReadinessStatus {
    for (let i = this.gateHistory.length - 1; i >= 0; i--) if (this.gateHistory[i].t <= t) return this.gateHistory[i].status;
    return "not_ready";
  }
  /** The ONLY way the raw prediction disappears (besides being replaced). Also resets acceptance evidence. */
  private clearRaw(reason: RawClearReason, inputStatus: string) {
    const now = this.now();
    if (!this.state.raw) { this.publish({ inputStatus }); return; }
    this.counters.rawPredictionClears++;
    this.counters.rawClearsByReason[reason]++;
    this.emit({ kind: "raw_clear", reason, atMs: now, sessionId: this.buffer.session?.sequenceId ?? null });
    this.publish({ inputStatus, raw: null, rawWindow: null, rawReceivedAt: null, lastRawClear: { reason, atMs: now },
      decision: decide(this.state.decision, null, now, this.state.settings, reason) });
  }
  /** Counts windows that became available on the 15 Hz phase since the previous poll. */
  private noteAvailable(available: number) {
    if (available <= this.lastAvailableEnd) return;
    for (let e = Math.max(this.lastAvailableEnd + WINDOW_GRID_STEP, FIRST_FULL_WINDOW_END); e <= available; e += WINDOW_GRID_STEP) {
      this.counters.uniqueWindowsAvailable++;
      if (!isTargetEnd(e, this.state.windowStep)) this.counters.rateLimited++;
    }
    this.lastAvailableEnd = available;
  }
  /** A timer here only polls; window identity and content come from the timestamp-based canonical grid. */
  tick(cameraActive = true): void {
    this.counters.schedulerTicks++;
    const now = this.now();
    if (!cameraActive || now - this.lastObservationAt > TRACKING_STALE_MS) {
      if (!this.stale) { this.stale = true; this.clearRaw(cameraActive ? "tracking_stale" : "camera_stopped", cameraActive ? "Tracking stale / waiting for observations" : "Camera stopped"); }
      else this.publish({});
      return;
    }
    const session = this.buffer.session;
    if (!session) { this.publish({}); return; }
    const available = latestAvailableEnd(this.buffer.latestEndIndex());
    this.noteAvailable(available);
    const fillCount = Math.min(BODY_ACTION_SPEC.length, Math.floor(available / WINDOW_GRID_STEP) + 1);
    const latest = this.buffer.latest().body;
    const hasBody = !!latest?.joints.some(j => j.valid);
    const recent = this.observations.filter(t => now - t <= 2000);
    const observationHz = recent.length > 1 ? (recent.length - 1) / ((recent[recent.length - 1] - recent[0]) / 1000) : 0;
    const patch: Partial<ActionSnapshot> = { fillCount, sessionElapsedMs: session.lastMs - session.anchorMs, observationHz, readiness: this.readinessSnapshot(), bodySource: this.latestSource,
      latestObservation: latest?.rejectedReason ?? (hasBody ? "valid body" : "no valid body"),
      windows: { ...this.state.windows, latestAvailable: available >= FIRST_FULL_WINDOW_END ? available : null } };
    // Explicit, wall-clock raw expiry. Single-frame dropouts never reach these thresholds.
    if (this.state.raw && now - this.lastValidBodyAt >= BODY_UNAVAILABLE_CLEAR_MS) this.clearRaw("body_unavailable", "No valid body");
    else if (this.state.raw && !this.state.rawStale && this.state.rawReceivedAt !== null && now - this.state.rawReceivedAt > rawStaleAfterMs(this.state.windowStep)) {
      this.clearRaw("raw_expired", "No new successful inference");
    }
    if (fillCount < BODY_ACTION_SPEC.length) { this.publish({ ...patch, inputStatus: "Collecting motion…" }); return; }
    if (this.state.modelStatus !== "ready" || !this.backend || !this.state.metadata) { this.publish(patch); return; }
    const target = latestTargetEnd(available, this.state.windowStep);
    if (target < FIRST_FULL_WINDOW_END) { this.publish({ ...patch, inputStatus: "Waiting for first cadence window" }); return; }
    if (target <= this.lastSubmittedEnd) {
      this.counters.duplicateWindowsSkipped++;
      this.publish(this.busy ? patch : { ...patch, inputStatus: "Waiting for new temporal window" });
      return;
    }
    if (this.busy) {
      this.counters.busySkipped++;
      this.publish({ ...patch, inputStatus: `Window ${target} due · inference busy` });
      return;
    }
    if (this.lastSubmittedEnd >= 0) this.counters.supersededWindows += Math.max(0, (target - this.lastSubmittedEnd) / (WINDOW_GRID_STEP * this.state.windowStep) - 1);
    this.lastSubmittedEnd = target;
    this.evaluate(target, session, now, patch);
  }
  private evaluate(end: number, session: { sequenceId: string; anchorMs: number }, now: number, patch: Partial<ActionSnapshot>) {
    const id = windowIdentity(session.sequenceId, end);
    const windows = { ...(patch.windows ?? this.state.windows), latestSubmitted: end };
    let record: BodyWindowRecord | null = null;
    const finishRejected = (status: BodyWindowStatus, detail: string, inputStatus: string, extra: Partial<ActionSnapshot> = {}) => {
      if (record) { record = { ...record, status, detail }; this.emit({ kind: "window", record }); }
      this.publish({ ...patch, ...extra, windows, inputStatus, lastWindow: record ?? this.state.lastWindow });
    };
    try {
      const encodeStart = this.now();
      const built = this.buffer.causalBodyWindow(BODY_ACTION_SPEC, end);
      const window = built?.window;
      if (!built || !window) { finishRejected("input_rejected", "window unavailable", "Window unavailable"); return; }
      const T = BODY_ACTION_SPEC.length, J = 15;
      const validTimesteps = Array.from({ length: T }, (_, t) => window.tensors.mask.subarray(t * J, (t + 1) * J).some(x => x === 1));
      const rootTimesteps = window.tensors.rootMask.reduce((a, b) => a + b, 0);
      const n = window.normalization;
      record = {
        id, anchorMs: window.anchorMs, startMs: window.timestampsMs[0] - window.anchorMs, endMs: window.timestampsMs[T - 1] - window.anchorMs,
        cutoffMs: built.cutoffMs, sampleCount: built.frameCount, shape: [1, 30, 64], tensorHash: null, status: "inferred", detail: null,
        usable: n.usable, validTimesteps: validTimesteps.filter(Boolean).length, latestTimestepValid: validTimesteps[T - 1], rootTimesteps,
        normalization: { scale: n.scale, scaleSampleCount: n.scaleSampleCount, yawRad: n.yawRad, yawEstimated: n.yawEstimated },
        motion: n.usable ? bodyMotionDiagnostics(window.tensors, BODY_ACTION_SPEC.stride) : null,
        submittedAtMs: null, completedAtMs: null, logits: null, probabilities: null, top1: null, accepted: null,
        gate: null as unknown as BodyGateDecision,
      };
      const windowPatch = { validTimesteps, rootTimesteps };
      const metadata = this.state.metadata!;
      // Every usable window is encoded for its diagnostic fingerprint; whether it is SUBMITTED is decided below.
      const encoded = n.usable ? encodeBodyActionInput(window.tensors, metadata.inputEncoding.standardization) : null;
      const tensorHash = encoded ? fnv1aFloat32(encoded) : null; // before the buffer is transferred to the worker
      // ---- TrackingMode capability + Body Readiness Gate (application decision; the tensor is never modified) ----
      const mode = this.trackingMode.current;
      const readinessAtCutoff = this.readinessAt(built.cutoffMs);
      const latestReadiness = this.gate.snapshot();
      const coverage = n.usable ? fullBodyWindowCoverage(window.tensors) : null;
      const blockedByGate = !modelEnabledIn(BODY_ACTION_V1_CAPABILITY, mode) ? "tracking_mode" as const
        : readinessAtCutoff !== "ready" && readinessAtCutoff !== "temporarily_partial" ? "body_not_ready" as const : null;
      const gate: BodyGateDecision = { trackingMode: mode, readiness: readinessAtCutoff, missingJoints: latestReadiness.missingJoints, missingRegions: latestReadiness.missingRegions,
        rootValid: latestReadiness.rootValid, windowClean: coverage?.clean ?? null, incompleteJoints: coverage?.incompleteJoints ?? [],
        rootSteps: coverage?.rootSteps ?? rootTimesteps, allowed: false, blockedReason: blockedByGate };
      record = { ...record, tensorHash, gate };
      if (blockedByGate === "tracking_mode") {
        this.counters.blockedTrackingMode++;
        finishRejected("blocked_tracking_mode", `${TRACKING_MODE_LABEL[mode]} mode`, `Body Actions off — ${TRACKING_MODE_LABEL[mode]} mode (V1 requires Full Body)`, windowPatch);
        return;
      }
      if (blockedByGate === "body_not_ready") {
        this.counters.blockedNotReady++;
        finishRejected("blocked_not_ready", `readiness ${readinessAtCutoff}`, `Waiting for full body (${readinessAtCutoff.replace("_", " ")})`, windowPatch);
        return;
      }
      if (!n.usable) { this.counters.preprocessingRejected++; finishRejected("preprocessing_rejected", n.reason, `Preprocessing rejected: ${n.reason}`, windowPatch); return; }
      if (!validTimesteps[T - 1]) { this.counters.trackingInvalid++; finishRejected("latest_timestep_missing", "no valid joint at the newest timestep", "Latest model timestep missing", windowPatch); return; }
      if (!coverage!.clean) {
        this.counters.blockedIncompleteWindow++;
        record = { ...record, gate: { ...gate, blockedReason: "incomplete_window" } };
        const worst = coverage!.incompleteJoints.map(x => `${x.joint} ${x.validSteps}/30`).concat(coverage!.rootSteps < T ? [`root ${coverage!.rootSteps}/30`] : []);
        finishRejected("blocked_incomplete_window", worst.join(", "), `Waiting for clean full-body history (${worst.slice(0, 3).join(", ")}${worst.length > 3 ? "…" : ""})`, windowPatch);
        return;
      }
      record = { ...record, gate: { ...gate, allowed: true } };
      const input = encoded!;
      const encodeMs = this.now() - encodeStart;
      const observedAt = this.lastObservationAt;
      const modelInput = summarizeBodyWindow(window);
      const sourceSnapshot = this.latestSource ? { ...this.latestSource, timestampMs: this.latestSource.timestampMs - session.anchorMs } : null;
      const submitted: BodyWindowRecord = { ...record, tensorHash, submittedAtMs: now };
      this.busy = true;
      this.counters.windowsSubmitted++;
      this.publish({ ...patch, ...windowPatch, windows, inputStatus: "Window submitted", inFlight: true, error: null, lastWindow: submitted });
      const generation = this.generation, inputGeneration = this.inputGeneration;
      const fillCount = patch.fillCount ?? this.state.fillCount;
      const latestObservation = patch.latestObservation ?? this.state.latestObservation;
      const backend = this.backend!;
      const sentAt = this.now();
      const endMs = submitted.endMs;
      void Promise.resolve().then(() => backend.run(input)).then(output => {
        if (generation !== this.generation || inputGeneration !== this.inputGeneration) return;
        const completedAt = this.now();
        if (completedAt - sentAt > MAX_RESULT_AGE_MS) {
          this.counters.staleResultsDiscarded++;
          this.emit({ kind: "window", record: { ...submitted, status: "stale_result", detail: `result after ${(completedAt - sentAt).toFixed(0)} ms`, completedAtMs: completedAt } });
          this.publish({ inputStatus: "Inference result too old · discarded" });
          return;
        }
        const raw = rawPrediction(output.logits, output.dims, metadata.outputLabels, endMs);
        if (!Number.isFinite(output.latencyMs) || output.latencyMs < 0) throw new Error("Invalid inference latency");
        const decision = decide(this.state.decision, raw, completedAt, this.state.settings);
        // History timestamps use session time, decision timers use the monotonic wall clock.
        if (decision.history !== this.state.decision.history && decision.history.length) decision.history = decision.history.map((entry, i) => i === 0 ? { ...entry, timestampMs: endMs } : entry);
        const completed = this.state.completed + 1;
        this.counters.successfulInferences++;
        this.counters.rawPredictionUpdates++;
        this.completions = [...this.completions.filter(t => completedAt - t <= 2000), completedAt];
        const span = this.completions.length > 1 ? (completedAt - this.completions[0]) / 1000 : 0;
        const timings: BodyInferenceTimings = { encodeMs, roundTripMs: completedAt - sentAt, inferenceMs: output.latencyMs, inputAgeMs: completedAt - observedAt };
        const done: BodyWindowRecord = { ...submitted, completedAtMs: completedAt, logits: Array.from(raw.logits), probabilities: [...raw.probabilities],
          top1: { ...raw.ranked[0] }, accepted: decision.detected ? { ...decision.detected } : null };
        this.emit({ kind: "window", record: done });
        const predictionHistory = this.state.predictionHistoryPaused ? this.state.predictionHistory : [{
          id: completed, sessionId: id.sessionId, window: id, timestampMs: raw.timestampMs, tensorHash: tensorHash!,
          top5: raw.ranked.slice(0, 5).map(action => ({ ...action })),
          detected: decision.detected ? { ...decision.detected } : null,
          decisionDiagnostics: decision.diagnostics!,
          modelInput, motion: submitted.motion!, sourceSnapshot,
          fillCount, validTimesteps: [...validTimesteps], rootTimesteps, latestObservation,
          latencyMs: output.latencyMs,
        }, ...this.state.predictionHistory].slice(0, PREDICTION_HISTORY_LIMIT);
        // RAW first-class: published on EVERY completed inference; the acceptance policy only shapes `decision`.
        this.publish({ raw, rawWindow: id, rawReceivedAt: completedAt, timings, actualHz: span > 0 ? (this.completions.length - 1) / span : 0,
          decision, completed, latencyMs: output.latencyMs, lastWindow: done, predictionHistory, rawStale: null,
          windows: { ...this.state.windows, latestCompleted: end, latestDisplayed: end },
          meanLatencyMs: ((this.state.meanLatencyMs ?? 0) * (completed - 1) + output.latencyMs) / completed });
      }).catch(error => {
        if (generation !== this.generation || inputGeneration !== this.inputGeneration) return;
        this.counters.inferenceFailures++;
        this.emit({ kind: "window", record: { ...submitted, status: "inference_failed", detail: String(error) } });
        this.clearRaw("inference_failed", "Inference failed");
        this.backend?.dispose();
        this.backend = null;
        this.publish({ modelStatus: "error", error: String(error) });
      }).finally(() => {
        if (generation === this.generation) { this.busy = false; this.publish({ inFlight: false }); }
      });
    } catch (error) {
      this.counters.inputRejected++;
      finishRejected("input_rejected", String(error), `Input rejected: ${String(error)}`);
    }
  }
  clearPredictionHistory() {
    this.publish({ predictionHistory: [] });
  }
  setPredictionHistoryPaused(paused: boolean) {
    this.publish({ predictionHistoryPaused: paused });
  }
  /**
   * Acceptance settings and cadence. `inferenceHz` (1–15) selects every k-th unique window with 15/k ≤ inferenceHz.
   * Resets ACCEPTANCE evidence only; raw predictions, windows and in-flight inferences are unaffected.
   */
  configure(patch: Partial<DecisionSettings>, inferenceHz?: number) {
    const settings = { ...this.state.settings, ...patch };
    validateDecisionSettings(settings);
    const [lo, hi] = BODY_INFERENCE_HZ_RANGE;
    let windowStep = this.state.windowStep;
    if (inferenceHz !== undefined) {
      if (!Number.isFinite(inferenceHz) || inferenceHz < lo || inferenceHz > hi) throw new Error(`Inference cadence must be ${lo}–${hi} Hz`);
      windowStep = windowStepForHz(inferenceHz);
    }
    this.publish({ settings, windowStep, inferenceHz: hzForWindowStep(windowStep),
      decision: { ...emptyDecision({ atMs: this.now(), reason: "settings_changed" }), history: this.state.decision.history } });
  }
  dispose() {
    this.generation++;
    this.backend?.dispose();
    this.backend = null;
    this.busy = false;
    this.resetInput();
    this.publish({ modelStatus: "idle", inFlight: false });
  }
}
