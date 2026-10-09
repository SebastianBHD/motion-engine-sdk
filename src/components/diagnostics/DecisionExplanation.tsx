"use client";
import type { DecisionDiagnostics } from "@/perception/bodyActions/model/decision";
import { MetricRow } from "../common/primitives";
import { ms, pct } from "@/ui/format";


/** Why the acceptance policy did (not) accept — one evaluation of the decision layer. */
export function DecisionExplanation({ d }: { d: DecisionDiagnostics }) {
  return <div className="decision-explanation" aria-label="Decision explanation">
    <MetricRow label="decision" value={<code>{d.decisionReason}</code>} />
    <MetricRow label="raw top-1" value={d.rawTop1 ? `${d.rawTop1.label} ${pct(d.rawTop1.probability, 1)}` : "none"} />
    <MetricRow label="accepted" value={d.detectedAction?.label ?? "No Action"} />
    <MetricRow label="candidate" value={`${d.candidateAction?.label ?? "none"} · ${d.candidateCount} / ${d.requiredCandidateCount} (${d.candidateReason})`} />
    <MetricRow label="enter threshold" value={`${pct(d.enterThreshold, 1)} · ${d.enterThresholdPassed ? "passed ✓" : "not passed"}`} />
    <MetricRow label="retain threshold" value={`${pct(d.retainThreshold, 1)} · ${d.retainThresholdPassed === null ? "n/a" : d.retainThresholdPassed ? "passed ✓" : "not passed"}`} />
    <MetricRow label="previous action" value={d.previousAction ? `${d.previousAction.label} ${pct(d.previousAction.probability, 1)}` : "none"} />
    <MetricRow label="release" value={d.releaseActive ? `${ms(d.releaseRemainingMs, 0)} remaining` : "none pending"} />
    <MetricRow label="cooldown (raw class)" value={d.cooldownActive ? `${d.cooldownAction?.label} · ${ms(d.cooldownRemainingMs, 0)}` : "none"} />
    <MetricRow label="other cooldowns" value={d.activeCooldowns.filter(c => c.action.index !== d.cooldownAction?.index).map(c => `${c.action.label} (${ms(c.remainingMs, 0)})`).join(", ") || "none"} />
    <MetricRow label="last evidence reset" value={d.lastReset ? `${d.lastReset.reason} · ${ms(d.evaluatedAtMs - d.lastReset.atMs, 0)} before` : "none"} />
  </div>;
}
