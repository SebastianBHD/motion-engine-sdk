/**
 * Turns runtime state changes into Developer Console events. Passive: it only READS snapshots / listens to events
 * (never push/tick/configure/initialize), does O(1) work per publish, and writes to a bounded store — so it cannot
 * change inference timing or model state.
 *
 * Logging policy (default — readable while moving):
 *   PREDICTION  Body: raw top-1 class change, top-1 probability change ≥ 25 pp, accepted-action transitions.
 *               Hand A / Hand B / Pair: top-1 change, appearance / disappearance, probability change ≥ 25 pp.
 *   READINESS   every Body readiness transition (with missing joints); inference resuming after a block.
 *   TRACKING    tracking mode changes, camera sessions, tracking state (tracking / partial / lost), hand input status.
 *   MODEL       model status changes.
 *   WARNING     window not submitted (only when the blocking reason changes), raw cleared / kept as LAST RAW,
 *               stale results discarded.
 *   ERROR       model / inference errors.
 *   PERFORMANCE periodic rate summary (every 5 s while the camera runs).
 * Verbose mode additionally logs EVERY Body inference and every Hand cycle.
 */
import { TRACKING_MODE_LABEL } from "@/motion/trackingMode";
import type { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { BodyWindowRecord } from "@/perception/bodyActions/diagnostics/diagnosticEvents";
import { jointLabel } from "@/perception/bodyActions/runtime/bodyReadiness";
import type { HandGestureRuntime, HandHypothesisKind } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { MotionStore } from "@/runtime/MotionStore";
import type { TrackingModeStore } from "@/runtime/TrackingModeStore";
import type { HandGesturePrediction } from "@/perception/handGestures/model/prediction";
import { ms, pct } from "../format";
import type { ConsoleStore } from "./ConsoleStore";

export const SIGNIFICANT_CONFIDENCE_CHANGE = 0.25;
export type PerformanceSample = { poseFps: number; handFps: number; renderFps: number; bodyHz: number; handHz: number; bodyLatencyMs: number | null; handLatencyMs: number | null };

const statusText = (s: string) => s.replace(/_/g, " ");

function describeBlock(w: BodyWindowRecord): string {
  switch (w.status) {
    case "blocked_not_ready": return "body not ready";
    case "blocked_incomplete_window": return `incomplete full-body history (${w.gate.incompleteJoints.slice(0, 3).map(j => `${jointLabel(j.joint)} ${j.validSteps}/30`).join(", ")}${w.gate.rootSteps < 30 ? ` · root ${w.gate.rootSteps}/30` : ""})`;
    case "latest_timestep_missing": return "newest timestep missing";
    case "preprocessing_rejected": return `preprocessing rejected (${w.detail})`;
    default: return statusText(w.status);
  }
}

export function attachRuntimeLogger(o: {
  console: ConsoleStore; body: BodyActionRuntime; hands: HandGestureRuntime; motion: MotionStore; trackingMode: TrackingModeStore;
  performance?: () => PerformanceSample | null; performanceIntervalMs?: number;
}): () => void {
  const log = o.console;
  const cleanups: (() => void)[] = [];

  // ---------------------------------------------------------------- Body
  let prevB = o.body.getSnapshot();
  let lastTop: { label: string; p: number } | null = null;
  let lastAccepted: string | null = prevB.decision.detected?.label ?? null;
  let lastBlock: string | null = null;
  cleanups.push(o.body.subscribe(() => {
    const s = o.body.getSnapshot();
    if (s === prevB) return;
    const p = prevB;
    prevB = s;
    if (s.modelStatus !== p.modelStatus) log.append({ category: s.modelStatus === "error" ? "error" : "model", source: "body", summary: `model ${s.modelStatus}${s.error ? ` · ${s.error}` : ""}` });
    const accepted = s.decision.detected?.label ?? null;
    if (s.completed > p.completed && s.raw) {
      const top = s.raw.ranked[0];
      const topChanged = !lastTop || lastTop.label !== top.label || Math.abs(lastTop.p - top.probability) >= SIGNIFICANT_CONFIDENCE_CHANGE;
      const acceptedChanged = accepted !== lastAccepted;
      if (log.verbose || topChanged || acceptedChanged) {
        const entry = s.predictionHistory[0]?.id === s.completed ? s.predictionHistory[0] : null;
        const lead = acceptedChanged ? `accepted → ${accepted ?? "none"} · ` : "";
        log.append({
          category: "prediction", source: "body",
          summary: `${lead}raw: ${top.label} ${pct(top.probability, 1)}${!acceptedChanged && accepted ? ` · accepted: ${accepted}` : ""}`,
          details: entry ? { kind: "bodyPrediction", entry } : { kind: "fields", fields: s.raw.ranked.slice(0, 5).map(r => [r.label, pct(r.probability, 1)]) },
        });
        lastTop = { label: top.label, p: top.probability };
        lastAccepted = accepted;
      }
    } else if (accepted !== lastAccepted) {
      log.append({ category: "prediction", source: "body", summary: `accepted → ${accepted ?? "none"}${s.decision.lastReset ? ` · ${statusText(s.decision.lastReset.reason)}` : ""}` });
      lastAccepted = accepted;
    }
    if (s.lastRawClear && s.lastRawClear !== p.lastRawClear) {
      log.append({ category: "warning", source: "body", summary: `raw prediction cleared · ${statusText(s.lastRawClear.reason)}` });
      lastTop = null;
    }
    if (s.rawStale && !p.rawStale) log.append({ category: "warning", source: "body", summary: `raw kept as LAST RAW · not actionable (${statusText(s.rawStale.reason)})` });
    if (s.counters.staleResultsDiscarded > p.counters.staleResultsDiscarded) log.append({ category: "warning", source: "body", summary: "inference result too old · discarded" });
    if (s.counters.inferenceFailures > p.counters.inferenceFailures) log.append({ category: "error", source: "body", summary: `inference failed${s.error ? ` · ${s.error}` : ""}` });
    const w = s.lastWindow;
    if (w && w !== p.lastWindow && w.status !== "blocked_tracking_mode" && w.status !== "stale_result" && w.status !== "inference_failed") {
      const block = w.status === "inferred" ? null : `${w.status}:${w.gate?.blockedReason ?? ""}`;
      if (block !== lastBlock) {
        if (block) log.append({ category: "warning", source: "body", summary: `window not submitted · ${describeBlock(w)}`, details: { kind: "fields", fields: [
          ["window", w.id.key], ["status", statusText(w.status)], ["detail", w.detail ?? "–"], ["valid timesteps", `${w.validTimesteps}/30`],
          ["root timesteps", `${w.rootTimesteps}/30`], ["readiness at cutoff", w.gate ? statusText(w.gate.readiness) : "–"],
          ["missing now", w.gate?.missingJoints.map(jointLabel).join(", ") || "none"], ["tensor", w.tensorHash ?? "–"],
        ] } });
        else if (lastBlock !== null) log.append({ category: "readiness", source: "body", summary: "clean full-body window · inference resumed" });
        lastBlock = block;
      }
    }
  }));
  cleanups.push(o.body.addDiagnosticListener(e => {
    if (e.kind === "readiness") {
      log.append({ category: "readiness", source: "body", summary: `${statusText(e.transition.from)} → ${statusText(e.transition.to)}${e.missingJoints.length && e.transition.to !== "ready" ? ` · missing: ${e.missingJoints.map(jointLabel).join(", ")}` : ""}`,
        details: { kind: "fields", fields: [["observation time", `${e.transition.atMs.toFixed(0)} ms`], ["missing joints", e.missingJoints.map(jointLabel).join(", ") || "none"]] } });
    } else if (e.kind === "session_reset") {
      lastTop = null; lastBlock = null;
    }
  }));

  // ---------------------------------------------------------------- Hands
  let prevH = o.hands.getSnapshot();
  const lastHand: Partial<Record<HandHypothesisKind, { label: string; p: number }>> = {};
  const handFields = (p: HandGesturePrediction): [string, string][] => [
    ["top-2", `${p.second.className} ${pct(p.second.probability, 1)}`], ["margin", pct(p.margin, 1)],
    ["masks A/B/pair", `${p.input.slotAMask}/${p.input.slotBMask}/${p.input.pairMask}`],
    ...p.ranked.slice(0, 5).map((r): [string, string] => [r.className, pct(r.probability, 1)]),
  ];
  cleanups.push(o.hands.subscribe(() => {
    const s = o.hands.getSnapshot();
    if (s === prevH) return;
    const p = prevH;
    prevH = s;
    if (s.modelStatus !== p.modelStatus) log.append({ category: s.modelStatus === "error" ? "error" : "model", source: "runtime", summary: `hand gesture model ${s.modelStatus}${s.error ? ` · ${s.error}` : ""}` });
    if (s.inputStatus !== p.inputStatus) {
      const text = { handInput: "hands present", noHandInput: "no hand input", trackingStale: "tracking stale", waitingForCamera: "waiting for camera" }[s.inputStatus];
      log.append({ category: "tracking", source: "tracking", summary: `hand input → ${text}` });
      if (s.inputStatus !== "handInput") for (const k of ["handA", "handB", "pair"] as const) delete lastHand[k];
    }
    if (s.cycle && s.cycle !== p.cycle && s.inputStatus === "handInput") {
      for (const kind of ["handA", "handB", "pair"] as const) {
        const pr = s.cycle[kind], prev = lastHand[kind];
        if (!pr) {
          if (prev) { log.append({ category: "prediction", source: kind, summary: "not present" }); delete lastHand[kind]; }
          continue;
        }
        if (log.verbose || !prev || prev.label !== pr.className || Math.abs(prev.p - pr.confidence) >= SIGNIFICANT_CONFIDENCE_CHANGE) {
          log.append({ category: "prediction", source: kind, summary: `${pr.className} ${pct(pr.confidence, 1)}${kind === "pair" ? " · hypothesis" : ""}`, details: { kind: "handPrediction", prediction: pr, fields: handFields(pr) } });
          lastHand[kind] = { label: pr.className, p: pr.confidence };
        }
      }
    }
    if (s.errors > p.errors) log.append({ category: "error", source: "runtime", summary: `hand gesture inference error${s.lastError ? ` · ${s.lastError}` : ""}` });
    if (s.staleDiscarded > p.staleDiscarded) log.append({ category: "warning", source: "runtime", summary: "hand gesture result too old · discarded" });
  }));

  // ---------------------------------------------------------------- Tracking
  cleanups.push(o.trackingMode.subscribe((mode, previous) => {
    log.append({ category: "tracking", source: "tracking", summary: `tracking mode → ${TRACKING_MODE_LABEL[mode]}`, details: { kind: "fields", fields: [["previous", TRACKING_MODE_LABEL[previous]]] } });
  }));
  let lastState: string | null = null;
  let lastSession: string | null = null;
  cleanups.push(o.motion.subscribe((motion, raw) => {
    if (raw.sessionId !== lastSession) {
      lastSession = raw.sessionId;
      lastState = null;
      log.append({ category: "tracking", source: "tracking", summary: `camera session ${raw.sessionId}`, details: { kind: "fields", fields: [["image", `${raw.image.width}×${raw.image.height}`]] } });
    }
    if (motion.tracking.state !== lastState) {
      lastState = motion.tracking.state;
      log.append({ category: motion.tracking.state === "lost" ? "warning" : "tracking", source: "tracking", summary: `tracking state → ${motion.tracking.state}`,
        details: { kind: "fields", fields: [["body confidence", motion.tracking.bodyConfidence.toFixed(2)], ["hands", `L ${motion.leftHand ? "✓" : "✗"} · R ${motion.rightHand ? "✓" : "✗"}`]] } });
    }
  }));
  if (o.performance) {
    const id = setInterval(() => {
      const p = o.performance!();
      if (!p) return;
      log.append({ category: "performance", source: "runtime",
        summary: `pose ${p.poseFps.toFixed(0)} fps · hands ${p.handFps.toFixed(0)} fps · render ${p.renderFps.toFixed(0)} fps · body ${p.bodyHz.toFixed(1)} Hz · hand ${p.handHz.toFixed(1)} Hz`,
        details: { kind: "fields", fields: [["body ONNX (mean)", ms(p.bodyLatencyMs)], ["hand ONNX (mean)", ms(p.handLatencyMs)]] } });
    }, o.performanceIntervalMs ?? 5000);
    cleanups.push(() => clearInterval(id));
  }
  return () => cleanups.forEach(c => c());
}
