/** Tracking health (camera + MediaPipe + render), polled at a low rate. Values rounded so the UI only updates on change. */
import type { MotionFrame } from "@/motion/types";
import type { TrackerMetrics } from "@/tracking/types/MotionTracker";
import type { Tone } from "./tone";

export type TrackingHealthVM = {
  camera: "off" | "running";
  resolution: string | null;
  /** Raw tracker state ("tracking" | "partial" | "lost"), "camera off" or "starting". */
  state: string;
  /** Short badge word: GOOD / PARTIAL / LOST / OFF / STARTING. */
  badge: string;
  tone: Tone;
  poseFps: number | null;
  handFps: number | null;
  poseLatencyMs: number | null;
  handLatencyMs: number | null;
  renderFps: number;
  bodyConfidence: number | null;
  hands: { left: boolean; right: boolean };
  backend: string | null;
  error: string | null;
};

export function selectTrackingHealth(input: {
  running: boolean; resolution: { width: number; height: number } | null; motion: MotionFrame | null;
  metrics: TrackerMetrics | null; renderFps: number; error: string | null;
}): TrackingHealthVM {
  const m = input.metrics, f = input.motion;
  const state = !input.running ? "camera off" : f?.tracking.state ?? "starting";
  const tone: Tone = input.error ? "bad" : !input.running ? "neutral" : state === "tracking" ? "good" : state === "partial" ? "warn" : state === "lost" ? "bad" : "neutral";
  const r = (x: number | undefined) => (x === undefined || !Number.isFinite(x) ? null : Math.round(x));
  return {
    camera: input.running ? "running" : "off",
    resolution: input.resolution ? `${input.resolution.width}×${input.resolution.height}` : null,
    state, tone,
    badge: !input.running ? "OFF" : state === "tracking" ? "GOOD" : state.toUpperCase(),
    poseFps: input.running ? r(m?.body.fps) : null, handFps: input.running ? r(m?.hands.fps) : null,
    poseLatencyMs: input.running && m ? Math.round(m.body.meanLatencyMs * 10) / 10 : null,
    handLatencyMs: input.running && m ? Math.round(m.hands.meanLatencyMs * 10) / 10 : null,
    renderFps: Math.round(input.renderFps),
    bodyConfidence: f ? Math.round(f.tracking.bodyConfidence * 100) / 100 : null,
    hands: { left: !!f?.leftHand, right: !!f?.rightHand },
    backend: m?.backend ?? null, error: input.error,
  };
}
