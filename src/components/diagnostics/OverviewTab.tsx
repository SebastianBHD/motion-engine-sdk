"use client";
import type { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { HandGestureRuntime } from "@/perception/handGestures/runtime/HandGestureRuntime";
import { usePolled } from "@/ui/useStoreSelector";
import type { TrackingHealthVM } from "@/ui/viewModels/tracking";
import { MetricRow, StatusBadge } from "../common/primitives";
import { ms } from "@/ui/format";


/** Performance and health at a glance + developer tools. */
export function OverviewTab({ health, body, hands, onCopyFrame, copyStatus }: {
  health: TrackingHealthVM | null; body: BodyActionRuntime; hands: HandGestureRuntime; onCopyFrame: () => void; copyStatus: string | null;
}) {
  const b = usePolled(() => { const s = body.getSnapshot(); return { status: s.modelStatus, hz: Math.round(s.actualHz * 10) / 10, cadence: s.inferenceHz, onnx: s.meanLatencyMs, rt: s.timings?.roundTripMs ?? null, completed: s.completed }; }, 500);
  const h = usePolled(() => { const s = hands.getSnapshot(); return { status: s.modelStatus, hz: Math.round(s.actualHz * 10) / 10, req: s.requestedHz, onnx: s.meanInferenceMs, rt: s.cycle?.timings.roundTripMs ?? null, completed: s.completed }; }, 500);
  const t = health;
  return <div className="diag-grid">
    <section className="diag-card"><h3>Camera & tracking</h3>
      <MetricRow label="camera" value={t?.resolution ?? "off"} />
      <MetricRow label="tracking" value={<StatusBadge tone={t?.tone ?? "neutral"}>{t?.state ?? "–"}</StatusBadge>} />
      <MetricRow label="pose FPS · mean latency" value={`${t?.poseFps ?? "–"} · ${ms(t?.poseLatencyMs)}`} />
      <MetricRow label="hand FPS · mean latency" value={`${t?.handFps ?? "–"} · ${ms(t?.handLatencyMs)}`} />
      <MetricRow label="render FPS" value={String(t?.renderFps ?? "–")} />
      <MetricRow label="backend" value={t?.backend ?? "–"} />
      <MetricRow label="hands (anatomical)" value={t ? `L ${t.hands.left ? "✓" : "✗"} · R ${t.hands.right ? "✓" : "✗"}` : "–"} />
      <MetricRow label="body confidence" value={t?.bodyConfidence?.toFixed(2) ?? "–"} />
      {t?.error && <MetricRow label="tracker error" value={t.error} tone="bad" />}
    </section>
    <section className="diag-card"><h3>Models</h3>
      <MetricRow label="Body Actions V1" value={b ? `${b.status} · ${b.hz} Hz (cadence ${b.cadence.toFixed(2)} Hz)` : "–"} />
      <MetricRow label="Body ONNX mean · round trip" value={b ? `${ms(b.onnx, 2)} · ${ms(b.rt)}` : "–"} />
      <MetricRow label="Body inferences" value={String(b?.completed ?? "–")} />
      <MetricRow label="Hand Gestures V1" value={h ? `${h.status} · ${h.hz} Hz (requested ${h.req} Hz)` : "–"} />
      <MetricRow label="Hand ONNX mean · round trip" value={h ? `${ms(h.onnx, 2)} · ${ms(h.rt)}` : "–"} />
      <MetricRow label="Hand cycles" value={String(h?.completed ?? "–")} />
    </section>
    <section className="diag-card"><h3>Tools</h3>
      <div className="button-row">
        <button type="button" onClick={onCopyFrame}>Copy MotionFrame JSON</button>
        {copyStatus && <span className="muted">{copyStatus}</span>}
      </div>
      <p className="muted">Reset mannequin and all tunable parameters are in Settings. Runtime events are in the Developer Console.</p>
    </section>
  </div>;
}
