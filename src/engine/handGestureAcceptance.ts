/**
 * Hand gesture ACCEPTANCE — new V1 behavior ABOVE the Hand Gestures model inference (V2; unchanged 17-class contract).
 *
 *   HandGestureCycle (raw A / B / Pair probabilities, each A/B tagged with its tracker hand at submission)
 *   ─► per ANATOMICAL hand: the generic acceptance policy `decide()` (the same pure state machine Body Actions uses:
 *      enter threshold + N confirmations, retain threshold, release delay, per-class cooldown)
 *   ─► accepted gesture per hand ─► start / end transitions
 *
 * Rules:
 *  1. `no_gesture` is never a gesture: if it is the accepted class, the hand has no active gesture.
 *  2. A class that requires two hands is never accepted from a single-hand hypothesis (treated as no gesture).
 *  3. The pair hypothesis never produces gestures (raw/experimental only, see the HandPredictionEvent).
 *  4. Hand loss, no prediction for a hand for HAND_PREDICTION_STALE_MS, or a new tracker hand (trackId) ends the
 *     active gesture and resets that hand's evidence.
 * Pure logic with an injected clock: no DOM, no timers.
 */
import { decide, emptyDecision, validateDecisionSettings, type DecisionSettings, type DecisionState } from "@/perception/bodyActions/model/decision";
import type { RawPrediction } from "@/perception/bodyActions/model/prediction";
import { HAND_GESTURES_V1_CLASSES } from "@/perception/handGestures/model/contract";
import type { HandGesturePrediction } from "@/perception/handGestures/model/prediction";
import type { HandGestureCycle, HandHypothesisSource } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { Side } from "@/output/types";
import type { AcceptancePreset, ActiveHandGesture, HandGestureEndReason, HandGestureLabel } from "./types";

/**
 * Internally controlled presets (not public configuration). The hand model runs at ~12 Hz, so a confirmation count
 * of N means ≈ N × 83 ms of agreement. Provisional values: tuned on the existing model's output behavior (raw
 * probabilities of clear gestures are typically > 0.9), not on a labelled live evaluation set.
 */
export const HAND_ACCEPTANCE_PRESETS: Readonly<Record<AcceptancePreset, DecisionSettings>> = Object.freeze({
  responsive: { enterConfidence: 0.7, retainConfidence: 0.5, confirmationCount: 2, releaseMs: 150, cooldownMs: 0 },
  conservative: { enterConfidence: 0.85, retainConfidence: 0.6, confirmationCount: 4, releaseMs: 300, cooldownMs: 250 },
});
for (const s of Object.values(HAND_ACCEPTANCE_PRESETS)) validateDecisionSettings(s);

/** A hand without a new prediction for this long loses its gesture (the hand runtime's own staleness bound). */
export const HAND_PREDICTION_STALE_MS = 500;

const KIND = new Map<string, string>(HAND_GESTURES_V1_CLASSES.map((c) => [c.name, c.kind]));
/** Accepted only if it is a single-hand gesture class (rules 1 and 2). */
const acceptable = (label: string | undefined): label is HandGestureLabel => label !== undefined && KIND.get(label) === "singleHand";

type HandState = { trackId: number | null; decision: DecisionState; active: ActiveHandGesture | null; lastPredictionAt: number };
export type HandGestureTransition =
  | { type: "start"; gesture: ActiveHandGesture }
  | { type: "end"; gesture: ActiveHandGesture; endedAt: number; reason: HandGestureEndReason };

const toRawPrediction = (p: HandGesturePrediction): RawPrediction => ({
  timestampMs: p.timestampMs,
  logits: p.logits,
  probabilities: Array.from(p.probabilities),
  ranked: p.ranked.map((r) => ({ index: r.classId, label: r.className, probability: r.probability })),
});

export class HandGestureAcceptance {
  private settings: DecisionSettings;
  private readonly hands: Record<Side, HandState> = { left: this.fresh(), right: this.fresh() };

  constructor(preset: AcceptancePreset = "responsive") {
    this.settings = HAND_ACCEPTANCE_PRESETS[preset];
  }

  private fresh(): HandState {
    return { trackId: null, decision: emptyDecision(), active: null, lastPredictionAt: -Infinity };
  }

  /** Currently active gestures (polling). */
  active(): ActiveHandGesture[] {
    return (["left", "right"] as const).map((s) => this.hands[s].active).filter((g): g is ActiveHandGesture => g !== null).map((g) => ({ ...g }));
  }

  /** Feeds one completed inference cycle. `now` = the engine clock at arrival. */
  onCycle(cycle: HandGestureCycle, now: number): HandGestureTransition[] {
    const out: HandGestureTransition[] = [];
    const slots: [HandGesturePrediction | null, HandHypothesisSource | null][] = [[cycle.handA, cycle.sources.handA], [cycle.handB, cycle.sources.handB]];
    for (const [prediction, source] of slots) {
      if (!prediction || !source) continue;
      if (this.hands[source.side].trackId !== source.trackId) {
        this.endAndReset(source.side, now, "trackChanged", out);
        this.hands[source.side].trackId = source.trackId;
      }
      const h = this.hands[source.side];
      h.lastPredictionAt = now;
      h.decision = decide(h.decision, toRawPrediction(prediction), now, this.settings);
      const detected = h.decision.detected;
      const label = acceptable(detected?.label) ? detected!.label as HandGestureLabel : null;
      if (h.active && h.active.gesture === label) {
        h.active = { ...h.active, confidence: detected!.probability };
        continue;
      }
      if (h.active) {
        out.push({ type: "end", gesture: h.active, endedAt: now, reason: label ? "replaced" : "released" });
        h.active = null;
      }
      if (label) {
        h.active = { hand: source.side, gesture: label, confidence: detected!.probability, trackId: source.trackId, startedAt: now };
        out.push({ type: "start", gesture: { ...h.active } });
      }
    }
    return out;
  }

  /**
   * Feeds the tracker's hands of each frame (side → trackId; absent = no hand). Ends gestures of hands that are gone,
   * changed track, or have not been predicted for HAND_PREDICTION_STALE_MS.
   */
  onTracking(present: Partial<Record<Side, number>>, now: number): HandGestureTransition[] {
    const out: HandGestureTransition[] = [];
    for (const side of ["left", "right"] as const) {
      const h = this.hands[side];
      const trackId = present[side];
      if (trackId === undefined) {
        if (h.trackId !== null || h.active) this.endAndReset(side, now, "handLost", out);
      } else if (h.trackId !== null && h.trackId !== trackId) {
        this.endAndReset(side, now, "trackChanged", out);
      } else if (h.active && now - h.lastPredictionAt > HAND_PREDICTION_STALE_MS) {
        this.endAndReset(side, now, "handLost", out);
      }
    }
    return out;
  }

  /** Ends everything (stop / dispose / module error) and forgets all evidence. */
  reset(now: number, reason: HandGestureEndReason): HandGestureTransition[] {
    const out: HandGestureTransition[] = [];
    for (const side of ["left", "right"] as const) this.endAndReset(side, now, reason, out);
    return out;
  }

  private endAndReset(side: Side, now: number, reason: HandGestureEndReason, out: HandGestureTransition[]) {
    const h = this.hands[side];
    if (h.active) out.push({ type: "end", gesture: h.active, endedAt: now, reason });
    this.hands[side] = this.fresh();
  }
}
