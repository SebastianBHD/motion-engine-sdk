/**
 * Body Actions view-models — the ONE interpretation of the Body runtime snapshot + TrackingMode for the UI.
 * Live cards, the probability panel, diagnostics and the console all use these selectors; no component
 * re-derives Body semantics itself. Read-only: never drives the runtime.
 */
import type { TrackingMode } from "@/motion/trackingMode";
import type { ActionSnapshot } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import { readinessGuidance, type BodyReadinessStatus, type BodyRegion } from "@/perception/bodyActions/runtime/bodyReadiness";
import type { Tone } from "./tone";

export type BodyCardVM = {
  kind: "off" | "model" | "waiting" | "live" | "stale";
  /** Big value: action label, or a short state word. */
  headline: string;
  probability: number | null;
  /** Second line: accepted action, missing regions, reason. */
  detail: string | null;
  accepted: string | null;
  /** Accepted action exists and differs from the raw top-1. */
  acceptedDiffers: boolean;
  tone: Tone;
};

export type ReadinessVM = {
  /** Body Actions V1 relevance: only Full Body mode uses the readiness gate. */
  applies: boolean;
  status: BodyReadinessStatus;
  label: string;
  tone: Tone;
  missingRegions: BodyRegion[];
  detail: string | null;
  guidance: string | null;
  /** Acquisition (ms toward the enter period) or clean-history (valid timesteps of the newest window) progress. */
  progress: { value: number; max: number; unit: "ms" | "steps"; label: string } | null;
};

const regionList = (r: readonly BodyRegion[]) => r.join(", ");

export function selectReadiness(b: ActionSnapshot, mode: TrackingMode): ReadinessVM {
  const r = b.readiness;
  const base = { status: r.status, missingRegions: [...r.missingRegions], guidance: readinessGuidance(r) };
  if (mode !== "fullBody") return { ...base, applies: false, label: "BODY ACTIONS OFF", tone: "neutral", detail: "Body Actions V1 requires Full Body", guidance: null, progress: null };
  if (r.lastFrameMs === null || r.visibleJoints.length === 0) return { ...base, applies: true, label: "NO BODY", tone: "warn", detail: "No body detected", progress: null };
  if (r.status === "acquiring") {
    const value = r.completeSince === null ? 0 : Math.min(r.enterMs, r.lastFrameMs - r.completeSince);
    return { ...base, applies: true, label: "ACQUIRING", tone: "info", detail: "Full body visible — confirming", progress: { value, max: r.enterMs, unit: "ms", label: `${value.toFixed(0)} / ${r.enterMs} ms` } };
  }
  if (r.status === "not_ready" || r.status === "disabled") {
    return { ...base, applies: true, label: "NOT READY", tone: "bad", detail: r.missingRegions.length ? `Missing: ${regionList(r.missingRegions)}` : "Body incomplete", progress: null };
  }
  const w = b.lastWindow;
  if (w?.status === "blocked_incomplete_window") {
    const value = Math.min(...w.gate.incompleteJoints.map(j => j.validSteps), w.gate.rootSteps);
    return { ...base, applies: true, label: "READY", tone: "info", detail: "Collecting clean full-body history",
      progress: { value, max: 30, unit: "steps", label: `${value} / 30 steps` } };
  }
  if (r.status === "temporarily_partial") return { ...base, applies: true, label: "READY", tone: "warn", detail: `Brief dropout: ${regionList(r.missingRegions) || "tracking"}`, progress: null };
  return { ...base, applies: true, label: "READY", tone: "good", detail: null, progress: null };
}

export function selectBodyCard(b: ActionSnapshot, mode: TrackingMode): BodyCardVM {
  const none = { probability: null, accepted: null, acceptedDiffers: false };
  if (mode === "upperBody") return { ...none, kind: "off", headline: "OFF", detail: "Full Body required", tone: "neutral" };
  if (mode === "handsOnly") return { ...none, kind: "off", headline: "OFF", detail: "Hands Only mode", tone: "neutral" };
  if (b.modelStatus !== "ready") return { ...none, kind: "model", headline: b.modelStatus === "error" ? "MODEL ERROR" : "LOADING MODEL", detail: b.error, tone: b.modelStatus === "error" ? "bad" : "neutral" };
  const readiness = selectReadiness(b, mode);
  const accepted = b.decision.detected?.label ?? null;
  const top = b.raw?.ranked[0] ?? null;
  if (readiness.status !== "ready" && readiness.status !== "temporarily_partial") {
    return { ...none, kind: "waiting", headline: readiness.label === "ACQUIRING" ? "ACQUIRING" : "WAITING", detail: readiness.detail, tone: readiness.tone === "bad" ? "warn" : readiness.tone };
  }
  if (top && !b.rawStale) {
    return { kind: "live", headline: top.label, probability: top.probability, accepted, acceptedDiffers: accepted !== null && accepted !== top.label,
      detail: accepted ? `accepted: ${accepted}` : "accepted: none", tone: "good" };
  }
  if (readiness.progress?.unit === "steps") return { ...none, kind: "waiting", headline: "WAITING", detail: `Clean history ${readiness.progress.label}`, tone: "info" };
  if (top && b.rawStale) return { ...none, kind: "stale", headline: top.label, probability: top.probability, detail: "last raw · not current", tone: "neutral" };
  return { ...none, kind: "waiting", headline: "NO PREDICTION", detail: b.lastRawClear ? `cleared: ${b.lastRawClear.reason.replace("_", " ")}` : "waiting for the first window", tone: "neutral" };
}
