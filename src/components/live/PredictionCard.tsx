"use client";
import { memo, type ReactNode } from "react";
import type { Tone } from "@/ui/viewModels/tone";

/** One glanceable model output: big label + big probability, one detail line. Fixed height → no layout shift. */
export const PredictionCard = memo(function PredictionCard({ title, badge, value, probability, detail, tone, live, label, children }: {
  title: string; badge?: ReactNode; value: string; probability: number | null; detail: ReactNode; tone: Tone; live: boolean; label: string; children?: ReactNode;
}) {
  return <section className={`prediction-card tone-${tone} ${live ? "is-live" : "is-idle"}`} aria-label={label}>
    <header><span className="prediction-title">{title}</span>{badge}</header>
    <div className="prediction-main">
      <span className="prediction-value" title={value}>{value}</span>
      {probability !== null && <span className="prediction-prob">{(100 * probability).toFixed(0)}<small>%</small></span>}
    </div>
    <div className="prediction-meter"><span style={{ transform: `scaleX(${probability ?? 0})` }} /></div>
    <div className="prediction-detail">{detail}</div>
    {children}
  </section>;
});
