"use client";
import { useState } from "react";
import type { Vec2 } from "@/math/types";
import { CANONICAL_HAND_PARENTS } from "@/perception/canonical/canonicalHandSpec";
import { HAND_GESTURES_V1_CLASSES } from "@/perception/handGestures/model/contract";
import type { HandGestureRuntime, HandSlotDiagnostics } from "@/perception/handGestures/runtime/HandGestureRuntime";
import { usePolled } from "@/ui/useStoreSelector";
import { HAND_STATUS_TEXT } from "@/ui/viewModels/hands";
import { MetricRow } from "../common/primitives";
import { ms } from "@/ui/format";

const f3 = (x: number) => x.toFixed(3);

/** Raw (unmirrored source) image-space joints of the slotted hands, fitted to their joint extent. */
function SlotsSketch({ slots }: { slots: [HandSlotDiagnostics | null, HandSlotDiagnostics | null] }) {
  const present = slots.filter((s): s is HandSlotDiagnostics => s !== null);
  if (!present.length) return null;
  const pts = present.flatMap((s) => s.joints);
  const minX = Math.min(...pts.map((p) => p.x)), maxX = Math.max(...pts.map((p) => p.x));
  const minY = Math.min(...pts.map((p) => p.y)), maxY = Math.max(...pts.map((p) => p.y));
  const W = 260, H = 160, pad = 12;
  const k = Math.min((W - 2 * pad) / Math.max(maxX - minX, 1e-6), (H - 2 * pad) / Math.max(maxY - minY, 1e-6));
  const at = (p: Vec2) => [pad + (p.x - minX) * k, pad + (p.y - minY) * k] as const;
  return <svg className="hg-sketch" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Slotted hand joints (unmirrored source image)">
    {slots.map((s, slot) => s && <g key={slot} className={slot === 0 ? "hg-slot-a" : "hg-slot-b"}>
      {s.joints.map((p, i) => {
        const parent = CANONICAL_HAND_PARENTS[i];
        if (parent < 0) return null;
        const [x1, y1] = at(s.joints[parent]);
        const [x2, y2] = at(p);
        return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} />;
      })}
      {s.joints.map((p, i) => { const [x, y] = at(p); return <circle key={i} cx={x} cy={y} r={i === 0 ? 3.5 : 2} />; })}
      {(() => { const [x, y] = at(s.wrist); return <><line className="hg-axis" x1={x} y1={y} x2={x + s.orientation.x * 28} y2={y + s.orientation.y * 28} /><text x={x + 5} y={y + 12}>{slot === 0 ? "A" : "B"}</text></>; })()}
    </g>)}
  </svg>;
}

/** Hand Gesture MLP internals at 4 Hz: input slots, runtime timings/counters, manual checklist, metadata. */
export function HandModelTab({ hands }: { hands: HandGestureRuntime }) {
  const s = usePolled(() => hands.getSnapshot(), 250, Object.is);
  const [tried, setTried] = useState<Record<number, boolean>>({});
  if (!s) return null;
  const input = s.input, live = s.inputStatus === "handInput" ? s.cycle : null;
  return <div className="diag-grid">
    {(s.modelStatus === "error" || s.modelStatus === "idle") && <section className="diag-card wide" role="alert">
      <h3>Hand gesture model {s.modelStatus}</h3>
      {s.error && <p className="error">{s.error}</p>}
      <div className="button-row"><button type="button" className="primary" onClick={() => void hands.initialize()}>Load / retry hand gesture model</button></div>
    </section>}
    <section className="diag-card"><h3>Current input</h3>
      <MetricRow label="status" value={HAND_STATUS_TEXT[s.inputStatus]} />
      <MetricRow label="hands reported / valid" value={input ? `${input.handsReported} / ${input.validHands}` : "–"} />
      <MetricRow label="invalid reasons" value={input ? (input.invalidReasons.filter(Boolean).join(", ") || "none") : "–"} />
      <MetricRow label="hypotheses" value={input?.hypotheses.length ? input.hypotheses.join(" + ") : "none (no inference)"} />
      <MetricRow label="F = 92 finite" value={input ? (input.summary.finite ? "yes" : "NO") : "–"} />
      <MetricRow label="frame" value={input ? `${input.sessionId} #${input.frameIndex}` : "–"} />
      {input?.slots.map((sl, k) => sl && <MetricRow key={k} label={`slot ${k ? "B" : "A"} (tracker hand ${sl.handIndex})`} value={`wrist (${f3(sl.wrist.x)}, ${f3(sl.wrist.y)}) · axis (${f3(sl.orientation.x)}, ${f3(sl.orientation.y)})`} />)}
      {input && <SlotsSketch slots={input.slots} />}
      <p className="muted">Slot A = smaller wrist x in the unmirrored image (appears on the RIGHT of a mirrored preview). Two valid hands → A alone, B alone and the PAIR hypothesis in one batched call; the pair has no “two hands, no gesture” class. No routing.</p>
    </section>
    <section className="diag-card"><h3>Runtime</h3>
      <MetricRow label="cycle batch size" value={live ? `${live.batchSize} (${live.batchSize === 3 ? "A + B + pair" : "single hand"})` : "–"} />
      <MetricRow label="ONNX (worker)" value={ms(live?.timings.inferenceMs, 2)} />
      <MetricRow label="mean ONNX · batch 1 / 3" value={`${ms(s.meanInferenceMsByBatch[1], 2)} / ${ms(s.meanInferenceMsByBatch[3], 2)}`} />
      <MetricRow label="worker round trip" value={ms(live?.timings.roundTripMs, 2)} />
      <MetricRow label="CanonicalHand2D + R1" value={ms(input?.featureMs, 2)} />
      <MetricRow label="total cycle latency" value={ms(live?.timings.totalMs, 2)} />
      <MetricRow label="requested / actual" value={`${s.requestedHz} Hz / ${s.actualHz.toFixed(1)} Hz`} />
      <MetricRow label="completed / busy" value={`${s.completed} / ${s.skippedBusy}`} />
      <MetricRow label="no-hand ticks / stale" value={`${s.noHandTicks} / ${s.staleDiscarded}`} />
      <MetricRow label="errors" value={`${s.errors}${s.lastError ? ` · ${s.lastError}` : ""}`} />
    </section>
    <section className="diag-card"><h3>Manual webcam checklist</h3>
      <table className="hg-table"><thead><tr><th>id</th><th>class</th><th>kind</th><th>tried</th></tr></thead>
        <tbody>{HAND_GESTURES_V1_CLASSES.map(c => <tr key={c.id}><td>{c.id}</td><td>{c.name}</td><td>{c.kind}</td>
          <td><input type="checkbox" aria-label={`tried ${c.name}`} checked={!!tried[c.id]} onChange={e => setTried(x => ({ ...x, [c.id]: e.target.checked }))} /></td></tr>)}</tbody>
      </table>
      <p className="muted">Live per-class probabilities are in the main probability panel. Two-hand tests: like + peace, like + relaxed, palm + fist, two relaxed hands, then hand_heart / take_picture / timeout — compare Hand A, Hand B and Pair.</p>
    </section>
    <details className="diag-card wide about"><summary>About Hand Gestures V1</summary>
      {s.metadata ? <>
        <MetricRow label="model" value={`${s.metadata.model} v${s.metadata.modelVersion} · ${s.modelStatus}`} />
        <MetricRow label="input / output" value={`${s.metadata.input.name} [B, ${s.metadata.input.shape[1]}] → ${s.metadata.output.name} [B, ${s.metadata.output.shape[1]}]`} />
        <MetricRow label="graph I/O shapes" value={s.backendInfo ? `[${s.backendInfo.inputShape?.join(", ") ?? "?"}] → [${s.backendInfo.outputShape?.join(", ") ?? "?"}]` : "–"} />
        <MetricRow label="normalization" value={s.metadata.normalizationEmbedded ? "embedded in ONNX" : "–"} />
        <MetricRow label="backend" value={s.backendInfo?.backend ?? "–"} />
        <MetricRow label="offline VAL / TEST macro-F1" value={`${s.metadata.valMacroF1?.toFixed(4) ?? "–"} / ${s.metadata.testMacroF1?.toFixed(4) ?? "–"}`} />
      </> : <p className="muted">Metadata not loaded ({s.modelStatus}).</p>}
    </details>
  </div>;
}
