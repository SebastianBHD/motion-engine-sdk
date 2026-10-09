/**
 * Development-only tracking quality metrics, computed locally from the
 * observation stream (no network, no persistence). Counters reset per session.
 */
import { isReliableBodyJoint, KEY_BODY_JOINTS } from "@/motion/observationValidity";
import type { HandSide, MotionObservation } from "@/motion/types";
import { RateMeter } from "@/utils/RateMeter";

/** Frames considered for the rolling continuity ratios. */
export const DIAGNOSTICS_WINDOW_FRAMES = 60;

export type HandDiagnostics = {
  /** Fraction of the last N processed frames in which this side had a hand. */
  presentRatio: number;
  /** Side switches of existing tracks this session. */
  sideSwitches: number;
  /** Frames with a truncated hand this session. */
  truncatedFrames: number;
  /** Frames with invalid geometry (geometryOk = false) this session. */
  invalidGeometryFrames: number;
};

export type TrackingDiagnosticsSnapshot = {
  sessionId: string | null;
  frames: number;
  processedFps: number;
  stepMs: number;
  meanStepMs: number;
  poseMs: number;
  handMs: number;
  captureMs: number;
  sharedImage: boolean | null;
  sideLogicVersion: number | null;
  bodyDetected: boolean;
  /** Fraction of KEY_BODY_JOINTS that are reliable in the latest frame. */
  bodyValidRatio: number;
  /** Mean of bodyValidRatio over the last N frames (0 for frames without a body). */
  meanBodyValidRatio: number;
  hands: Record<HandSide, HandDiagnostics>;
  /** Session totals of the hand de-duplication / body-gate decisions. */
  assignment: {
    duplicatesRemoved: number;
    framesWithOverlappingHandsKept: number;
    framesBodyEvidenceDisabled: number;
  };
};

export class TrackingDiagnostics {
  private sessionId: string | null = null;
  private frames = 0;
  private readonly rate = new RateMeter();
  private readonly stepMeter = new RateMeter();
  private last: MotionObservation | null = null;
  private bodyRatios: number[] = [];
  private present: Record<HandSide, boolean[]> = { left: [], right: [] };
  private assignment = { duplicatesRemoved: 0, framesWithOverlappingHandsKept: 0, framesBodyEvidenceDisabled: 0 };
  private counters: Record<HandSide, Omit<HandDiagnostics, "presentRatio">> = {
    left: { sideSwitches: 0, truncatedFrames: 0, invalidGeometryFrames: 0 },
    right: { sideSwitches: 0, truncatedFrames: 0, invalidGeometryFrames: 0 },
  };

  record(obs: MotionObservation, now = performance.now()): void {
    if (obs.sessionId !== this.sessionId) this.reset(obs.sessionId);
    this.frames++;
    this.last = obs;
    this.rate.tick(now, obs.diagnostics?.totalMs);
    if (obs.diagnostics) this.stepMeter.tick(now, obs.diagnostics.totalMs);
    this.push(this.bodyRatios, bodyValidRatio(obs));
    const a = obs.handAssignment;
    if (a) {
      this.assignment.duplicatesRemoved += a.duplicatesRemoved;
      if (a.overlappingKept > 0) this.assignment.framesWithOverlappingHandsKept++;
      if (a.detections > 0 && !a.body.plausible) this.assignment.framesBodyEvidenceDisabled++;
    }
    for (const side of ["left", "right"] as const) {
      const hand = side === "left" ? obs.leftHand : obs.rightHand;
      this.push(this.present[side], !!hand);
      if (!hand) continue;
      const c = this.counters[side];
      if (hand.meta.track.sideSwitched) c.sideSwitches++;
      if (hand.meta.quality.truncated) c.truncatedFrames++;
      if (!hand.meta.quality.geometryOk) c.invalidGeometryFrames++;
    }
  }

  snapshot(now = performance.now()): TrackingDiagnosticsSnapshot {
    const d = this.last?.diagnostics;
    const mean = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
    const ratio = (xs: boolean[]) => (xs.length ? xs.filter(Boolean).length / xs.length : 0);
    return {
      sessionId: this.sessionId,
      frames: this.frames,
      processedFps: this.rate.rate(now),
      stepMs: d?.totalMs ?? 0,
      meanStepMs: this.stepMeter.meanDurationMs,
      poseMs: d?.poseMs ?? 0,
      handMs: d?.handMs ?? 0,
      captureMs: d?.captureMs ?? 0,
      sharedImage: d ? d.sharedImage : null,
      sideLogicVersion: d?.sideLogicVersion ?? null,
      bodyDetected: !!this.last?.body,
      bodyValidRatio: this.last ? bodyValidRatio(this.last) : 0,
      meanBodyValidRatio: mean(this.bodyRatios),
      hands: {
        left: { presentRatio: ratio(this.present.left), ...this.counters.left },
        right: { presentRatio: ratio(this.present.right), ...this.counters.right },
      },
      assignment: { ...this.assignment },
    };
  }

  reset(sessionId: string | null = null): void {
    this.sessionId = sessionId;
    this.frames = 0;
    this.rate.reset();
    this.stepMeter.reset();
    this.last = null;
    this.bodyRatios = [];
    this.present = { left: [], right: [] };
    this.assignment = { duplicatesRemoved: 0, framesWithOverlappingHandsKept: 0, framesBodyEvidenceDisabled: 0 };
    for (const side of ["left", "right"] as const) {
      this.counters[side] = { sideSwitches: 0, truncatedFrames: 0, invalidGeometryFrames: 0 };
    }
  }

  private push<T>(xs: T[], v: T) {
    xs.push(v);
    if (xs.length > DIAGNOSTICS_WINDOW_FRAMES) xs.shift();
  }
}

export function bodyValidRatio(obs: MotionObservation): number {
  if (!obs.body) return 0;
  const body = obs.body;
  return KEY_BODY_JOINTS.filter((n) => isReliableBodyJoint(body[n])).length / KEY_BODY_JOINTS.length;
}
