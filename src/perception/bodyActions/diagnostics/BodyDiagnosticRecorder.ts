/**
 * Developer-only Body diagnostic recorder. A passive listener of BodyActionRuntime's diagnostic events: it never
 * calls push/tick/configure, so recording cannot change which windows are evaluated or what the model sees.
 */
import type { BodyActionRuntime, BodyRuntimeCounters } from "../runtime/BodyActionRuntime";
import type { BodyDiagnosticEvent } from "./diagnosticEvents";
import {
  BODY_RECORDING_FORMAT, BODY_RECORDING_VERSION, compactBodyFrame, EXPECTED_MODEL_LABEL, labelGroup, normalizeLabel, recordingContract,
  type BodyDiagnosticRecording, type BodyRecordingSession,
} from "./recording";

/** Hard cap (≈ 5 min at 30 Hz) so a forgotten recording cannot grow without bound. */
export const MAX_RECORDED_FRAMES = 9000;

export type RecorderStatus = {
  recording: boolean;
  label: string | null;
  startedAtMs: number | null;
  frames: number;
  windows: number;
  inferred: number;
  /** Raw top-1 tally of inferred windows in this recording. */
  top1: Record<string, number>;
  truncated: boolean;
  last: BodyDiagnosticRecording | null;
};
const idle = (last: BodyDiagnosticRecording | null = null): RecorderStatus =>
  ({ recording: false, label: null, startedAtMs: null, frames: 0, windows: 0, inferred: 0, top1: {}, truncated: false, last });

export class BodyDiagnosticRecorder {
  private status: RecorderStatus = idle();
  private listeners = new Set<() => void>();
  private detach: (() => void) | null = null;
  private draft: BodyDiagnosticRecording | null = null;
  private frameCount = 0;
  constructor(private readonly runtime: BodyActionRuntime, private readonly now: () => number = () => performance.now()) {}
  getSnapshot = (): RecorderStatus => this.status;
  subscribe = (listener: () => void): (() => void) => { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; };
  private publish(patch: Partial<RecorderStatus>) {
    this.status = { ...this.status, ...patch };
    this.listeners.forEach(l => l());
  }

  start(rawLabel: string, notes = "") {
    const label = normalizeLabel(rawLabel);
    if (!label) throw new Error("A label is required");
    if (this.draft) this.stop();
    const s = this.runtime.getSnapshot();
    const startedAtMs = this.now();
    const sessions: BodyRecordingSession[] = [];
    const preroll = this.runtime.diagnosticPreroll();
    if (preroll) sessions.push({ sessionId: preroll.sessionId, anchorMs: preroll.anchorMs, frames: preroll.frames.map(compactBodyFrame) });
    this.frameCount = preroll?.frames.length ?? 0;
    this.draft = {
      format: BODY_RECORDING_FORMAT, version: BODY_RECORDING_VERSION, label, labelGroup: labelGroup(label),
      expectedModelLabel: EXPECTED_MODEL_LABEL[label] ?? null, notes, createdAt: new Date().toISOString(),
      startedAtMs, stoppedAtMs: startedAtMs, truncated: false, contract: recordingContract(),
      model: s.metadata ? { modelId: s.metadata.modelId, modelVersion: s.metadata.modelVersion, modelHash: s.metadata.modelHash, outputLabels: [...s.metadata.outputLabels] } : null,
      runtime: { windowStep: s.windowStep, inferenceHz: s.inferenceHz, decisionSettings: { ...s.settings } },
      trackingMode: this.runtime.trackingMode.current, readinessAtStart: s.readiness.status,
      readinessPolicy: { requiredJoints: [...s.readiness.requiredJoints], requiresRoot: s.readiness.requiresRoot, enterMs: s.readiness.enterMs, exitMs: s.readiness.exitMs,
        cleanWindow: "every joint and root mask = 1 over all 30 timesteps" },
      trackingModeChanges: [], readinessTransitions: [],
      sessions, windows: [], rawClears: [], counters: { start: cloneCounters(s.counters), stop: cloneCounters(s.counters) },
    };
    this.detach = this.runtime.addDiagnosticListener(e => this.onEvent(e));
    this.publish({ ...idle(this.status.last), recording: true, label, startedAtMs, frames: this.frameCount });
  }

  private onEvent(event: BodyDiagnosticEvent) {
    const d = this.draft;
    if (!d) return;
    if (event.kind === "observation") {
      if (this.frameCount >= MAX_RECORDED_FRAMES) { if (!d.truncated) { d.truncated = true; this.publish({ truncated: true }); } return; }
      let session = d.sessions.at(-1);
      if (!session || session.sessionId !== event.sessionId) d.sessions.push(session = { sessionId: event.sessionId, anchorMs: event.anchorMs, frames: [] });
      session.frames.push(compactBodyFrame(event.frame));
      this.frameCount++;
      if (this.frameCount % 15 === 0) this.publish({ frames: this.frameCount });
    } else if (event.kind === "window") {
      d.windows.push(structuredClone(event.record));
      const top = event.record.status === "inferred" ? event.record.top1?.label : null;
      this.publish({
        frames: this.frameCount, windows: d.windows.length, inferred: this.status.inferred + (top ? 1 : 0),
        top1: top ? { ...this.status.top1, [top]: (this.status.top1[top] ?? 0) + 1 } : this.status.top1,
      });
    } else if (event.kind === "raw_clear") {
      d.rawClears.push({ reason: event.reason, atMs: event.atMs, sessionId: event.sessionId });
    } else if (event.kind === "tracking_mode") {
      d.trackingModeChanges.push({ mode: event.mode, atMs: event.atMs });
    } else if (event.kind === "readiness") {
      d.readinessTransitions.push({ transition: { ...event.transition }, missingJoints: [...event.missingJoints], atMs: event.atMs });
    }
  }

  stop(): BodyDiagnosticRecording | null {
    const d = this.draft;
    if (!d) return null;
    this.detach?.();
    this.detach = null;
    this.draft = null;
    d.stoppedAtMs = this.now();
    d.counters.stop = cloneCounters(this.runtime.getSnapshot().counters);
    this.publish({ ...idle(d), frames: this.frameCount, windows: d.windows.length, inferred: this.status.inferred, top1: this.status.top1, truncated: d.truncated });
    return d;
  }

  dispose() {
    this.detach?.();
    this.detach = null;
    this.draft = null;
  }
}

const cloneCounters = (c: BodyRuntimeCounters): BodyRuntimeCounters => ({ ...c, rawClearsByReason: { ...c.rawClearsByReason } });
