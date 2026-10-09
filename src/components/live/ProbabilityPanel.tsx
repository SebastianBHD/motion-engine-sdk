"use client";
/** LIVE MODEL DETAIL: full probability distributions. "All" shows the four models side by side; a single tab enlarges one. */
import { useCallback, useState } from "react";
import type { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { HandGestureRuntime, HandGestureSnapshot, HandHypothesisKind } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { TrackingModeStore } from "@/runtime/TrackingModeStore";
import { useStoreSelector, useStore } from "@/ui/useStoreSelector";
import { selectBodyCard } from "@/ui/viewModels/body";
import { bodyDistribution, handDistribution, type DistributionVM } from "@/ui/viewModels/distributions";
import { handPrediction, selectHandSlots } from "@/ui/viewModels/hands";
import { ProbabilityBars } from "../common/ProbabilityBars";
import { Tabs } from "../common/Tabs";

type View = "all" | "body" | HandHypothesisKind;
const TITLES: Record<Exclude<View, "all">, string> = { body: "Body", handA: "Hand A", handB: "Hand B", pair: "Pair hypothesis" };

function Distribution({ title, vm, dense, note }: { title: string; vm: DistributionVM; dense: boolean; note?: string }) {
  const top = vm.state === "empty" ? null : vm.rows.find(r => r.rank === 1);
  return <section className={`distribution state-${vm.state}`} aria-label={`${title} probabilities`}>
    <header><h3>{title}</h3><span className="distribution-top">{top ? `${top.label} ${(100 * top.probability).toFixed(1)}%` : vm.note}</span></header>
    {/* Always one note line (possibly blank) so the four columns' bars stay aligned. */}
    <p className="distribution-note">{note ?? (vm.state === "stale" ? vm.note : null) ?? " "}</p>
    <ProbabilityBars vm={vm} label={`${title} class probabilities`} dense={dense} />
  </section>;
}

export function ProbabilityPanel({ body, hands, trackingMode }: { body: BodyActionRuntime; hands: HandGestureRuntime; trackingMode: TrackingModeStore }) {
  const [view, setView] = useState<View>("all");
  const mode = useStore(trackingMode);
  const selectBody = useCallback((s: ReturnType<BodyActionRuntime["getSnapshot"]>) => bodyDistribution(s, selectBodyCard(s, mode).kind === "live"), [mode]);
  const bodyVm = useStoreSelector(body.subscribe, body.getSnapshot, selectBody);
  const selectHands = useCallback((s: HandGestureSnapshot) => {
    const slots = selectHandSlots(s);
    return (["handA", "handB", "pair"] as const).map((k, i) => handDistribution(handPrediction(s, k), slots[i].detail));
  }, []);
  const [a, b, pair] = useStoreSelector(hands.subscribe, hands.getSnapshot, selectHands);
  const vms: Record<Exclude<View, "all">, DistributionVM> = { body: bodyVm, handA: a, handB: b, pair };
  const shown = view === "all" ? (["body", "handA", "handB", "pair"] as const) : [view];
  return <section className="probability-panel" aria-label="Live model probabilities">
    <header className="probability-header">
      <h2>Live model probabilities</h2>
      <Tabs label="Probability view" size="sm" value={view} onChange={setView}
        tabs={[{ id: "all", label: "All" }, { id: "body", label: "Body" }, { id: "handA", label: "Hand A" }, { id: "handB", label: "Hand B" }, { id: "pair", label: "Pair" }]} />
    </header>
    <div className={`distributions ${view === "all" ? "grid-4" : "single"}`}>
      {shown.map(k => <Distribution key={k} title={TITLES[k]} vm={vms[k]} dense={view === "all"}
        note={k === "pair" ? "Hypothesis for A + B together — not routed" : undefined} />)}
    </div>
  </section>;
}
