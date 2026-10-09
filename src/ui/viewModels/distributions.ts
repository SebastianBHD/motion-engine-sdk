/**
 * Probability distributions for the live bars, in FIXED class order (rows never reorder → no layout shift);
 * rank marks top-1 / top-2.
 */
import { HAND_GESTURES_V1_CLASSES } from "@/perception/handGestures/model/contract";
import type { HandGesturePrediction } from "@/perception/handGestures/model/prediction";
import type { ActionSnapshot } from "@/perception/bodyActions/runtime/BodyActionRuntime";

export type DistributionRow = { index: number; label: string; probability: number; rank: number; accepted: boolean };
export type DistributionVM = {
  state: "live" | "stale" | "empty";
  rows: DistributionRow[];
  /** Short reason when empty/stale. */
  note: string | null;
};

function rows(labels: readonly string[], probabilities: ArrayLike<number> | null, acceptedIndex: number | null): DistributionRow[] {
  const p = labels.map((_, i) => (probabilities ? probabilities[i] : 0));
  const order = p.map((x, i) => [x, i] as const).sort((a, b) => b[0] - a[0] || a[1] - b[1]).map(([, i]) => i);
  const rank = new Array<number>(labels.length);
  order.forEach((i, r) => { rank[i] = probabilities ? r + 1 : 0; });
  return labels.map((label, i) => ({ index: i, label, probability: p[i], rank: rank[i], accepted: acceptedIndex === i }));
}

export const HAND_LABELS: readonly string[] = HAND_GESTURES_V1_CLASSES.map(c => c.name);

export function bodyDistribution(b: ActionSnapshot, bodyLive: boolean): DistributionVM {
  const labels = b.metadata?.outputLabels ?? [];
  if (!b.raw) return { state: "empty", rows: rows(labels, null, null), note: bodyLive ? "No prediction yet" : "Body Actions not running" };
  const state = b.rawStale || !bodyLive ? "stale" : "live";
  return { state, rows: rows(labels, b.raw.probabilities, b.decision.detected?.index ?? null), note: state === "stale" ? "Last raw — not current" : null };
}

export function handDistribution(p: HandGesturePrediction | null, missing: string): DistributionVM {
  if (!p) return { state: "empty", rows: rows(HAND_LABELS, null, null), note: missing };
  return { state: "live", rows: rows(HAND_LABELS, p.probabilities, null), note: null };
}
