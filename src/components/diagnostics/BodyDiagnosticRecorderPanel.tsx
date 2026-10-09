"use client";
/** Developer-only Body diagnostic recorder: label → Record → Stop → Download (JSON, ML data only — no video). */
import { useEffect, useState } from "react";
import type { BodyDiagnosticRecorder } from "@/perception/bodyActions/diagnostics/BodyDiagnosticRecorder";
import { BODY_DIAGNOSTIC_LABELS, normalizeLabel, recordingFileName, type BodyDiagnosticRecording } from "@/perception/bodyActions/diagnostics/recording";
import { useStore } from "@/ui/useStoreSelector";

const CUSTOM = "__custom__";
const GROUP_TITLES: Record<keyof typeof BODY_DIAGNOSTIC_LABELS, string> = { negative: "Negative / idle", known: "Known actions", ood: "Other / out of distribution" };

function download(recording: BodyDiagnosticRecording) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(recording)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = recordingFileName(recording);
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** View of the app-lifetime recorder: closing this panel (or the Diagnostics sheet) never stops a recording. */
export function BodyDiagnosticRecorderPanel({ recorder }: { recorder: BodyDiagnosticRecorder }) {
  const s = useStore(recorder);
  const [choice, setChoice] = useState<string>(BODY_DIAGNOSTIC_LABELS.negative[0]);
  const [custom, setCustom] = useState("");
  const [notes, setNotes] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [clock, setClock] = useState(0);
  useEffect(() => {
    if (!s.recording) return;
    const t = setInterval(() => setClock(performance.now()), 250);
    return () => clearInterval(t);
  }, [s.recording]);
  const label = choice === CUSTOM ? normalizeLabel(custom) : choice;
  const tally = Object.entries(s.top1).sort((a, b) => b[1] - a[1]);
  const start = () => {
    try { setError(null); recorder.start(label, notes); } catch (e) { setError(String(e)); }
  };
  const command = "python3 research/body-actions/training/analyze_body_recordings.py <files…> --all-windows --mask-probe";
  return <section className="diag-card body-recorder" aria-label="Body diagnostic recorder">
    <h3>Body diagnostic recorder · ML data only, no video</h3>
    <p className="muted">Pick what you will do, press Record, hold or perform it for a few seconds, press Stop, then Download.</p>
    <div className="recorder-form">
    <label className="field"><span className="field-label">Label</span>
      <select value={choice} disabled={s.recording} onChange={e => setChoice(e.target.value)}>
        {(Object.keys(BODY_DIAGNOSTIC_LABELS) as (keyof typeof BODY_DIAGNOSTIC_LABELS)[]).map(group =>
          <optgroup key={group} label={GROUP_TITLES[group]}>
            {BODY_DIAGNOSTIC_LABELS[group].map(l => <option key={l} value={l}>{l}</option>)}
          </optgroup>)}
        <option value={CUSTOM}>custom…</option>
      </select>
    </label>
    {choice === CUSTOM && <label className="field"><span className="field-label">Custom label</span><input value={custom} disabled={s.recording} onChange={e => setCustom(e.target.value)} placeholder="e.g. idle_leaning" /></label>}
    <label className="field"><span className="field-label">Notes</span><input value={notes} disabled={s.recording} onChange={e => setNotes(e.target.value)} placeholder="optional (lighting, distance…)" /></label>
    </div>
    <div className="button-row">
      {s.recording
        ? <button className="primary" onClick={() => recorder.stop()}>■ Stop</button>
        : <button className="primary" onClick={start} disabled={!label}>● Record “{label || "…"}”</button>}
      {s.last && !s.recording && <button onClick={() => download(s.last!)}>Download {recordingFileName(s.last)}</button>}
    </div>
    {error && <p className="error" role="alert">{error}</p>}
    <p className={s.recording ? "recorder-live" : undefined}>{s.recording ? <strong>● RECORDING “{s.label}” · {(((clock || s.startedAtMs!) - s.startedAtMs!) / 1000).toFixed(1)} s</strong> : s.last ? `Last: “${s.last.label}”` : "Idle"}
      {" "}· frames {s.frames} · windows {s.windows} · inferred {s.inferred}{s.truncated ? " · TRUNCATED (frame cap)" : ""}</p>
    {tally.length > 0 && <p className="muted">Raw top-1 in this recording: {tally.map(([l, n]) => `${l} ${n}`).join(" · ")}</p>}
    <details><summary>Offline analysis</summary>
      <p className="muted">Reproduces every window with the frozen Python pipeline, then reports per-label distributions, open-set signals and the readiness gate.</p>
      <div className="button-row"><code className="command">{command}</code><button type="button" onClick={() => void navigator.clipboard?.writeText(command)}>Copy</button></div>
    </details>
  </section>;
}
