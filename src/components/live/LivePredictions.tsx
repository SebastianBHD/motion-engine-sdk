"use client";
/**
 * PRIMARY live state: Tracking · Body · Hand A · Hand B · Pair, readable at a glance. Each card subscribes to
 * exactly the view-model it shows (re-renders only when that changes). Read-only: never drives a runtime.
 */
import { useCallback } from "react";
import { TRACKING_MODE_LABEL } from "@/motion/trackingMode";
import type { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { HandGestureRuntime } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { TrackingModeStore } from "@/runtime/TrackingModeStore";
import { useStoreSelector, useStore } from "@/ui/useStoreSelector";
import { selectBodyCard, selectReadiness } from "@/ui/viewModels/body";
import { selectHandSlots } from "@/ui/viewModels/hands";
import type { TrackingHealthVM } from "@/ui/viewModels/tracking";
import { LinkButton, Progress, StatusBadge } from "../common/primitives";
import { PredictionCard } from "./PredictionCard";

export type DiagnosticsTarget = "overview" | "tracking" | "body" | "hands" | "foundation" | "recorder";

function TrackingCard({ trackingMode, health, onDetails }: { trackingMode: TrackingModeStore; health: TrackingHealthVM | null; onDetails: () => void }) {
  const mode = useStore(trackingMode);
  const h = health;
  return <PredictionCard title="TRACKING" label="Tracking" value={TRACKING_MODE_LABEL[mode].toUpperCase()} probability={null} live tone={h?.tone ?? "neutral"}
    badge={<StatusBadge tone={h?.tone ?? "neutral"} title={`tracking state: ${h?.state ?? "camera off"}`}>{h?.badge ?? "OFF"}</StatusBadge>}
    detail={h?.camera === "running"
      ? <>pose {h.poseFps ?? "–"} fps · hands {h.handFps ?? "–"} fps <LinkButton label="Tracking diagnostics" onClick={onDetails}>details</LinkButton></>
      : <>camera off</>} />;
}

function BodyCard({ body, trackingMode, onDetails }: { body: BodyActionRuntime; trackingMode: TrackingModeStore; onDetails: () => void }) {
  const mode = useStore(trackingMode);
  const select = useCallback((s: ReturnType<BodyActionRuntime["getSnapshot"]>) => ({ card: selectBodyCard(s, mode), readiness: selectReadiness(s, mode) }), [mode]);
  const { card, readiness } = useStoreSelector(body.subscribe, body.getSnapshot, select);
  return <PredictionCard title="BODY" label="Body" value={card.headline} probability={card.probability} tone={card.tone} live={card.kind === "live"}
    badge={readiness.applies ? <StatusBadge tone={readiness.tone} title={readiness.guidance ?? undefined}>{readiness.label}</StatusBadge> : <StatusBadge>OFF</StatusBadge>}
    detail={<>
      {card.acceptedDiffers ? <strong className="accepted-diff">{card.detail}</strong> : card.detail}
      {readiness.applies && <LinkButton label="Body readiness details" onClick={onDetails}>details</LinkButton>}
    </>}>
    {readiness.applies && readiness.progress && card.kind !== "live" && <Progress value={readiness.progress.value} max={readiness.progress.max} label={readiness.progress.label} tone={readiness.tone} />}
    {readiness.applies && readiness.guidance && card.kind === "waiting" && <p className="prediction-hint">{readiness.guidance}</p>}
  </PredictionCard>;
}

function HandCards({ hands }: { hands: HandGestureRuntime }) {
  const slots = useStoreSelector(hands.subscribe, hands.getSnapshot, selectHandSlots);
  return <>{slots.map(s => <PredictionCard key={s.slot} title={s.title} label={s.title === "PAIR" ? "Pair hypothesis" : s.title} value={s.label ?? s.detail.toUpperCase()}
    probability={s.probability} tone={s.tone} live={s.present}
    badge={s.slot === "pair" ? <StatusBadge tone="info">hypothesis</StatusBadge> : undefined}
    detail={s.present ? s.detail : s.slot === "pair" ? "not routed · A+B together" : " "} />)}</>;
}

export function LivePredictions({ body, hands, trackingMode, health, onOpenDiagnostics }: {
  body: BodyActionRuntime; hands: HandGestureRuntime; trackingMode: TrackingModeStore; health: TrackingHealthVM | null;
  onOpenDiagnostics: (target: DiagnosticsTarget) => void;
}) {
  return <section className="live-predictions" aria-label="Live predictions">
    <TrackingCard trackingMode={trackingMode} health={health} onDetails={() => onOpenDiagnostics("tracking")} />
    <BodyCard body={body} trackingMode={trackingMode} onDetails={() => onOpenDiagnostics("body")} />
    <HandCards hands={hands} />
  </section>;
}
