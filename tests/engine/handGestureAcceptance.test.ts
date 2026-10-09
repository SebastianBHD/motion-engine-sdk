import { describe, expect, it } from "vitest";
import { HAND_ACCEPTANCE_PRESETS, HAND_PREDICTION_STALE_MS, HandGestureAcceptance, type HandGestureTransition } from "@/engine/handGestureAcceptance";
import { HAND_GESTURES_V1_LABELS } from "@/perception/handGestures/model/contract";
import { buildHandGesturePrediction, type HandGesturePrediction } from "@/perception/handGestures/model/prediction";
import type { HandGestureCycle, HandHypothesisSource } from "@/perception/handGestures/runtime/HandGestureRuntime";

const id = (name: string) => HAND_GESTURES_V1_LABELS.indexOf(name as (typeof HAND_GESTURES_V1_LABELS)[number]);
/** A real prediction object whose top class `name` has (roughly) probability p. */
function prediction(name: string, p = 0.95, t = 0): HandGesturePrediction {
  const logits = new Float32Array(17).fill(0);
  logits[id(name)] = Math.log((p * 16) / (1 - p));
  return buildHandGesturePrediction({
    logits, dims: [1, 17], timestampMs: t, frameIndex: 0, sessionId: "s",
    input: { handCount: 1, slotAMask: 1, slotBMask: 0, pairMask: 0, finite: true },
    timings: { featureMs: 0, roundTripMs: 0, inferenceMs: 0, totalMs: 0 },
  });
}
const src = (side: "left" | "right", trackId = side === "left" ? 1 : 2, handIndex = 0): HandHypothesisSource => ({ side, trackId, handIndex });
function cycle(a: [HandGesturePrediction, HandHypothesisSource], b?: [HandGesturePrediction, HandHypothesisSource], pair?: HandGesturePrediction): HandGestureCycle {
  return {
    timestampMs: 0, frameIndex: 0, sessionId: "s", handA: a[0], handB: b?.[0] ?? null, pair: pair ?? null,
    sources: { handA: a[1], handB: b?.[1] ?? null }, batchSize: b ? 3 : 1, timings: a[0].timings,
  };
}
const starts = (ts: HandGestureTransition[]) => ts.filter((t) => t.type === "start").map((t) => `${t.gesture.hand}:${t.gesture.gesture}`);
const ends = (ts: HandGestureTransition[]) => ts.filter((t) => t.type === "end").map((t) => `${t.gesture.hand}:${t.gesture.gesture}:${(t as { reason: string }).reason}`);
/** Feeds the same single-hand prediction every 83 ms (≈ 12 Hz); returns all transitions. */
function feed(acc: HandGestureAcceptance, name: string, n: number, t0 = 0, side: "left" | "right" = "right", trackId?: number, p = 0.95) {
  const out: HandGestureTransition[] = [];
  for (let i = 0; i < n; i++) out.push(...acc.onCycle(cycle([prediction(name, p), src(side, trackId)]), t0 + i * 83));
  return out;
}

describe("Hand gesture acceptance presets", () => {
  it("are the documented internal values", () => {
    expect(HAND_ACCEPTANCE_PRESETS.responsive).toEqual({ enterConfidence: 0.7, retainConfidence: 0.5, confirmationCount: 2, releaseMs: 150, cooldownMs: 0 });
    expect(HAND_ACCEPTANCE_PRESETS.conservative).toEqual({ enterConfidence: 0.85, retainConfidence: 0.6, confirmationCount: 4, releaseMs: 300, cooldownMs: 250 });
  });
  it("responsive accepts after 2 agreeing cycles, conservative after 4", () => {
    const r = new HandGestureAcceptance("responsive");
    expect(starts(feed(r, "like", 1))).toEqual([]);
    expect(starts(feed(r, "like", 1, 83))).toEqual(["right:like"]);
    const c = new HandGestureAcceptance("conservative");
    expect(starts(feed(c, "like", 3))).toEqual([]);
    expect(starts(feed(c, "like", 1, 3 * 83))).toEqual(["right:like"]);
  });
  it("below the enter threshold nothing is accepted", () => {
    expect(starts(feed(new HandGestureAcceptance(), "like", 10, 0, "right", undefined, 0.6))).toEqual([]);
  });
});

describe("Hand gesture lifecycle", () => {
  it("start once, no repeated events while active; confidence updates for polling", () => {
    const acc = new HandGestureAcceptance();
    const ts = feed(acc, "point", 10);
    expect(starts(ts)).toEqual(["right:point"]);
    expect(ends(ts)).toEqual([]);
    expect(acc.active()).toEqual([expect.objectContaining({ hand: "right", gesture: "point", trackId: 2 })]);
  });

  it("no_gesture is never a gesture: it releases the active gesture and never starts one", () => {
    const acc = new HandGestureAcceptance();
    expect(starts(feed(acc, "no_gesture", 10))).toEqual([]);
    feed(acc, "fist", 3, 1000);
    const ts = feed(acc, "no_gesture", 10, 2000);
    expect(ends(ts)).toEqual(["right:fist:released"]);
    expect(starts(ts)).toEqual([]);
    expect(acc.active()).toEqual([]);
  });

  it("a two-hand class from a single-hand hypothesis is never accepted", () => {
    const acc = new HandGestureAcceptance();
    for (const name of ["hand_heart", "take_picture", "timeout"]) expect(starts(feed(acc, name, 10))).toEqual([]);
    expect(acc.active()).toEqual([]);
  });

  it("a different gesture replaces the active one (end, then start)", () => {
    const acc = new HandGestureAcceptance();
    feed(acc, "like", 3);
    const ts = feed(acc, "palm", 6, 1000);
    expect(ends(ts)).toEqual(["right:like:replaced"]);
    expect(starts(ts)).toEqual(["right:palm"]);
  });

  it("hand loss ends the gesture; a new track id ends it too", () => {
    const acc = new HandGestureAcceptance();
    feed(acc, "peace", 3);
    expect(ends(acc.onTracking({ right: 2 }, 300))).toEqual([]);
    expect(ends(acc.onTracking({}, 333))).toEqual(["right:peace:handLost"]);
    feed(acc, "peace", 3, 1000);
    expect(ends(acc.onTracking({ right: 7 }, 1300))).toEqual(["right:peace:trackChanged"]);
    expect(acc.active()).toEqual([]);
  });

  it("a new track id in a cycle ends the old gesture before evaluating the new hand", () => {
    const acc = new HandGestureAcceptance();
    feed(acc, "ok", 3, 0, "right", 2);
    const ts = feed(acc, "ok", 2, 1000, "right", 5);
    expect(ends(ts)).toEqual(["right:ok:trackChanged"]);
    expect(starts(ts)).toEqual(["right:ok"]);
    expect(acc.active()[0].trackId).toBe(5);
  });

  it("a hand that stops being predicted (e.g. invalid for the model) loses its gesture after the stale bound", () => {
    const acc = new HandGestureAcceptance();
    feed(acc, "call", 3);
    expect(ends(acc.onTracking({ right: 2 }, 166 + HAND_PREDICTION_STALE_MS - 1))).toEqual([]);
    expect(ends(acc.onTracking({ right: 2 }, 166 + HAND_PREDICTION_STALE_MS + 1))).toEqual(["right:call:handLost"]);
  });

  it("two hands are independent anatomical streams; the pair hypothesis never produces events", () => {
    const acc = new HandGestureAcceptance();
    const ts: HandGestureTransition[] = [];
    for (let i = 0; i < 3; i++) {
      ts.push(...acc.onCycle(cycle([prediction("like"), src("left", 1, 1)], [prediction("dislike"), src("right", 2, 0)], prediction("hand_heart", 0.99)), i * 83));
    }
    expect(starts(ts).sort()).toEqual(["left:like", "right:dislike"]);
    expect(acc.active().map((g) => g.gesture).sort()).toEqual(["dislike", "like"]);
  });

  it("reset ends everything with the given reason", () => {
    const acc = new HandGestureAcceptance();
    feed(acc, "four", 3);
    expect(ends(acc.reset(500, "stopped"))).toEqual(["right:four:stopped"]);
    expect(acc.active()).toEqual([]);
  });
});
