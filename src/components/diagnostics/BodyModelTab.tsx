"use client";
import type { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { TrackingMode } from "@/motion/trackingMode";
import { usePolled } from "@/ui/useStoreSelector";
import { selectReadiness } from "@/ui/viewModels/body";
import { MetricRow } from "../common/primitives";
import { DecisionExplanation } from "./DecisionExplanation";
import { ModelInputDiagnostics } from "./ModelInputDiagnostics";
import { ReadinessDetail } from "./ReadinessDetail";
import { ms, pct } from "@/ui/format";

const same = Object.is;

/** Body pipeline internals at 4 Hz: readiness, window/gate, scheduler counters, latency, decision, model input, metadata. */
export function BodyModelTab({ body, mode }: { body: BodyActionRuntime; mode: TrackingMode }) {
  const s = usePolled(() => body.getSnapshot(), 250, same);
  if (!s) return null;
  const c = s.counters, w = s.windows, lw = s.lastWindow, latest = s.predictionHistory[0] ?? null, raw = s.raw;
  const clears = Object.entries(c.rawClearsByReason).filter(([, n]) => n > 0).map(([r, n]) => `${r} ${n}`).join(" · ") || "none";
  return <div className="diag-grid">
    {(s.modelStatus === "error" || s.modelStatus === "idle") && <section className="diag-card wide" role="alert">
      <h3>Body model {s.modelStatus}</h3>
      {s.error && <p className="error">{s.error}</p>}
      <div className="button-row"><button type="button" className="primary" onClick={() => void body.initialize()}>Load / retry Body model</button></div>
    </section>}
    <section className="diag-card wide"><h3>Readiness</h3><ReadinessDetail s={s} vm={selectReadiness(s, mode)} /></section>
    <section className="diag-card"><h3>Raw output</h3>
      <MetricRow label="raw top-1" value={raw ? `${raw.ranked[0].label} ${pct(raw.ranked[0].probability, 1)}` : "none"} />
      <MetricRow label="top-2 · margin" value={raw ? `${raw.ranked[1].label} ${pct(raw.ranked[1].probability, 1)} · ${pct(raw.ranked[0].probability - raw.ranked[1].probability, 1)}` : "–"} />
      <MetricRow label="window" value={s.rawWindow?.key ?? "–"} />
      <MetricRow label="state" value={!raw ? (s.lastRawClear ? `cleared · ${s.lastRawClear.reason}` : "–") : s.rawStale ? `LAST RAW · ${s.rawStale.reason}` : "current"} />
      <MetricRow label="accepted" value={s.decision.detected?.label ?? "none"} />
      <p className="muted">Uncalibrated 17-way closed-set scores (no idle class).</p>
    </section>
    <section className="diag-card"><h3>Window & gate</h3>
      <MetricRow label="input" value={s.inputStatus} />
      <MetricRow label="windows avail / sub / done" value={`${w.latestAvailable ?? "–"} / ${w.latestSubmitted ?? "–"} / ${w.latestCompleted ?? "–"}`} />
      <MetricRow label="last window" value={lw ? `${lw.id.endGridIndex} · ${lw.status}` : "–"} />
      <MetricRow label="valid steps · root" value={lw ? `${lw.validTimesteps}/30 · ${lw.rootTimesteps}/30` : "–"} />
      <MetricRow label="gate" value={lw?.gate ? (lw.gate.allowed ? "submitted" : `blocked · ${lw.gate.blockedReason ?? lw.status}`) : "–"} />
      <MetricRow label="incomplete joints" value={lw?.gate?.incompleteJoints.map(j => `${j.joint} ${j.validSteps}/30`).join(", ") || "none"} />
      <MetricRow label="tensor" value={lw?.tensorHash ?? "–"} />
      <MetricRow label="observations ≤ cutoff" value={lw ? String(lw.sampleCount) : "–"} />
    </section>
    <section className="diag-card"><h3>Scheduler counters</h3>
      <MetricRow label="ticks · unique windows" value={`${c.schedulerTicks} · ${c.uniqueWindowsAvailable}`} />
      <MetricRow label="submitted · successful" value={`${c.windowsSubmitted} · ${c.successfulInferences}`} />
      <MetricRow label="duplicate · cadence-skipped · superseded" value={`${c.duplicateWindowsSkipped} · ${c.rateLimited} · ${c.supersededWindows}`} />
      <MetricRow label="busy" value={String(c.busySkipped)} />
      <MetricRow label="blocked mode · not ready · incomplete" value={`${c.blockedTrackingMode} · ${c.blockedNotReady} · ${c.blockedIncompleteWindow}`} />
      <MetricRow label="rejected preproc · newest missing · input" value={`${c.preprocessingRejected} · ${c.trackingInvalid} · ${c.inputRejected}`} />
      <MetricRow label="stale discarded · failures" value={`${c.staleResultsDiscarded} · ${c.inferenceFailures}`} />
      <MetricRow label="readiness losses" value={String(c.readinessLosses)} />
      <MetricRow label="raw updates · clears" value={`${c.rawPredictionUpdates} · ${c.rawPredictionClears} (${clears})`} />
    </section>
    <section className="diag-card"><h3>Cadence & latency</h3>
      <MetricRow label="cadence" value={`every ${s.windowStep === 1 ? "" : `${s.windowStep}th `}window · ${s.inferenceHz.toFixed(2)} Hz`} />
      <MetricRow label="actual" value={`${s.actualHz.toFixed(1)} Hz`} />
      <MetricRow label="observations" value={`${s.observationHz.toFixed(1)} /s`} />
      <MetricRow label="window build + encode" value={ms(s.timings?.encodeMs)} />
      <MetricRow label="worker round trip" value={ms(s.timings?.roundTripMs)} />
      <MetricRow label="ONNX latest · mean" value={`${ms(s.latencyMs)} · ${ms(s.meanLatencyMs)}`} />
      <MetricRow label="newest observation → raw" value={ms(s.timings?.inputAgeMs)} />
      <MetricRow label="in flight" value={s.inFlight ? "yes" : "no"} />
    </section>
    <section className="diag-card"><h3>Acceptance decision (latest)</h3>
      {s.decision.diagnostics ? <DecisionExplanation d={s.decision.diagnostics} /> : <p className="muted">No evaluation yet.</p>}
    </section>
    <section className="diag-card wide"><h3>Model input of the latest inference</h3>
      {latest ? <ModelInputDiagnostics input={latest.modelInput} source={latest.sourceSnapshot} /> : <p className="muted">No inference yet.</p>}
      <p className="muted">Per-inference history (top-5, decision, model input) lives in the Developer Console — enable Verbose to log every inference.</p>
    </section>
    <details className="diag-card wide about"><summary>About Body Actions V1</summary>
      {s.metadata ? <>
        <MetricRow label="model" value={`${s.metadata.modelId} v${s.metadata.modelVersion} · ${s.modelStatus}`} />
        <MetricRow label="hash" value={s.metadata.modelHash} />
        <MetricRow label="input → output" value="float32 [1,30,64] → logits [1,17] · WASM worker, 1 thread" />
        <MetricRow label="window" value="30 timesteps × stride 2 on the 30 Hz grid (15 Hz) · 1.933 s span" />
        <MetricRow label="classes" value={s.metadata.outputLabels.join(", ")} />
      </> : <p className="muted">Metadata not loaded ({s.modelStatus}).</p>}
    </details>
  </div>;
}
