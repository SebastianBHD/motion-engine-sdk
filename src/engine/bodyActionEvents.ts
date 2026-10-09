/**
 * Body Actions V1 → public lifecycle. Pure derivation from the UNCHANGED runtime snapshot:
 *  - start / end from transitions of the existing acceptance decision (`decision.detected`) — no new policy;
 *  - readiness from the existing Body Readiness Gate state;
 *  - (advanced) the raw prediction of every completed inference.
 */
import type { ActionSnapshot } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { BodyActionLabel } from "@/perception/bodyActions/model/labels";
import type { ActiveBodyAction, BodyActionEndReason, BodyReadiness, BodyRegion, BodyPredictionEvent } from "./types";

export type BodyTransition =
  | { type: "start"; action: ActiveBodyAction }
  | { type: "end"; action: ActiveBodyAction; endedAt: number; reason: BodyActionEndReason };

/** Why the accepted action disappeared, from the reason the runtime recorded when it invalidated its input. */
function endReason(s: ActionSnapshot): BodyActionEndReason {
  switch (s.decision.lastReset?.reason) {
    case "tracking_mode": return "trackingModeChanged";
    case "body_not_ready": return "notReady";
    case "session_reset": return "stopped";
    case "inference_failed": return "error";
    default: return "released";
  }
}

export function publicReadiness(s: ActionSnapshot, applies: boolean): BodyReadiness {
  const r = s.readiness;
  if (!applies || r.status === "disabled") return { status: "notApplicable", missingRegions: [] };
  const missingRegions = [...r.missingRegions] as BodyRegion[];
  if (r.lastFrameMs === null || r.visibleJoints.length === 0) return { status: "noBody", missingRegions };
  switch (r.status) {
    case "acquiring": return { status: "acquiring", missingRegions };
    case "ready": return { status: "ready", missingRegions };
    case "temporarily_partial": return { status: "partial", missingRegions };
    default: return { status: "notReady", missingRegions };
  }
}

const sameReadiness = (a: BodyReadiness, b: BodyReadiness) =>
  a.status === b.status && a.missingRegions.length === b.missingRegions.length && a.missingRegions.every((r, i) => r === b.missingRegions[i]);

export class BodyActionEvents {
  private active: ActiveBodyAction | null = null;
  private readiness: BodyReadiness = { status: "notApplicable", missingRegions: [] };
  private completed = 0;

  getActive(): ActiveBodyAction | null {
    return this.active ? { ...this.active } : null;
  }
  getReadiness(): BodyReadiness {
    return { ...this.readiness, missingRegions: [...this.readiness.missingRegions] };
  }

  /** Called on every runtime snapshot change. `applies` = module ready and the tracking mode runs Body Actions. */
  update(s: ActionSnapshot, applies: boolean, now: number): { transitions: BodyTransition[]; readiness: BodyReadiness | null; prediction: Omit<BodyPredictionEvent, "type"> | null } {
    const transitions: BodyTransition[] = [];
    const detected = s.decision.detected;
    const label = (detected?.label ?? null) as BodyActionLabel | null;
    if (this.active && this.active.action === label) {
      this.active = { ...this.active, confidence: detected!.probability };
    } else {
      if (this.active) transitions.push({ type: "end", action: this.active, endedAt: now, reason: label ? "replaced" : endReason(s) });
      this.active = label ? { action: label, confidence: detected!.probability, startedAt: now } : null;
      if (this.active) transitions.push({ type: "start", action: { ...this.active } });
    }
    const readiness = publicReadiness(s, applies);
    const readinessChanged = !sameReadiness(readiness, this.readiness);
    this.readiness = readiness;
    let prediction: Omit<BodyPredictionEvent, "type"> | null = null;
    if (s.completed > this.completed && s.raw) {
      prediction = {
        probabilities: s.raw.ranked.map((r) => ({ label: r.label as BodyActionLabel, probability: r.probability })),
        accepted: label,
        readiness: this.getReadiness(),
        timings: { inferenceMs: s.timings?.inferenceMs ?? 0, roundTripMs: s.timings?.roundTripMs ?? 0, inputAgeMs: s.timings?.inputAgeMs ?? 0 },
      };
    }
    this.completed = s.completed;
    return { transitions, readiness: readinessChanged ? this.getReadiness() : null, prediction };
  }

  /** Ends the active action (stop / dispose / module error). */
  reset(now: number, reason: BodyActionEndReason): BodyTransition[] {
    const out: BodyTransition[] = this.active ? [{ type: "end", action: this.active, endedAt: now, reason }] : [];
    this.active = null;
    this.completed = 0;
    return out;
  }
}
