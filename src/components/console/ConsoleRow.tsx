"use client";
import { memo, useState } from "react";
import { CONSOLE_SOURCE_LABEL, type ConsoleEntry } from "@/ui/console/ConsoleStore";
import { DecisionExplanation } from "../diagnostics/DecisionExplanation";
import { ModelInputDiagnostics } from "../diagnostics/ModelInputDiagnostics";
import { pct } from "@/ui/format";

const time = (t: number) => { const d = new Date(t); return `${d.toLocaleTimeString([], { hour12: false })}.${String(d.getMilliseconds()).padStart(3, "0")}`; };

function Fields({ fields }: { fields: [string, string][] }) {
  return <dl className="console-fields">{fields.map(([k, v], i) => <div key={i}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>;
}

function Details({ e }: { e: ConsoleEntry }) {
  const d = e.details;
  if (!d) return <p className="muted">No further details.</p>;
  if (d.kind === "fields") return <Fields fields={d.fields} />;
  if (d.kind === "handPrediction") return <Fields fields={d.fields} />;
  const x = d.entry;
  return <div className="console-body-detail">
    <Fields fields={[
      ["window", x.window.key], ["window end", `${(x.timestampMs / 1000).toFixed(2)} s`], ["tensor", x.tensorHash], ["ONNX latency", `${x.latencyMs.toFixed(2)} ms`],
      ["valid body / root timesteps", `${x.validTimesteps.filter(Boolean).length}/30 · ${x.rootTimesteps}/30`],
      ...x.top5.map((r): [string, string] => [r.label, pct(r.probability, 1)]),
    ]} />
    <DecisionExplanation d={x.decisionDiagnostics} />
    <details><summary>Model input (exact window)</summary><ModelInputDiagnostics input={x.modelInput} source={x.sourceSnapshot} /></details>
  </div>;
}

/** One structured event; click to expand its details. Memoized: existing rows never re-render on new events. */
export const ConsoleRow = memo(function ConsoleRow({ e }: { e: ConsoleEntry }) {
  const [open, setOpen] = useState(false);
  return <div className={`console-row cat-${e.category} ${open ? "open" : ""}`} role="listitem">
    <button type="button" className="console-row-summary" aria-expanded={open} onClick={() => setOpen(o => !o)}>
      <time>{time(e.time)}</time>
      <span className={`console-cat cat-${e.category}`}>{e.category.toUpperCase()}</span>
      <span className="console-src">{CONSOLE_SOURCE_LABEL[e.source]}</span>
      <span className="console-summary">{e.summary}</span>
    </button>
    {open && <div className="console-row-details"><Details e={e} /></div>}
  </div>;
});
