/**
 * UI view-models are the single interpretation of runtime state: Body card / readiness / hand slots /
 * distributions, built from REAL runtime snapshots (deterministic simulator).
 */
import { describe, expect, it } from "vitest";
import { selectBodyCard, selectReadiness } from "@/ui/viewModels/body";
import { bodyDistribution, handDistribution, HAND_LABELS } from "@/ui/viewModels/distributions";
import { handPrediction, selectHandSlots } from "@/ui/viewModels/hands";
import { selectTrackingHealth } from "@/ui/viewModels/tracking";
import { structurallyEqual } from "@/ui/viewModels/equality";
import { bodyStream } from "../fixtures/bodyStream";
import { simulate } from "../bodyActions/bodySimulation";
import type { BodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";

const FULL = { flickeringLegs: false, dropoutRate: 0 } as const;
const confident = (cls: number, p: number): BodyActionBackend => ({
  initialize: async () => {}, dispose() {},
  run: async () => ({ logits: Float32Array.from({ length: 17 }, (_, i) => (i === cls ? Math.log(p) : Math.log((1 - p) / 16))), dims: [1, 17], latencyMs: 1 }),
});

describe("Body card + readiness view-models", () => {
  it("live Full Body: raw label + probability; accepted shown separately", async () => {
    const { runtime } = await simulate(bodyStream({ seed: 1, durationMs: 4000, ...FULL }), { backend: confident(9, 0.9) });
    const s = runtime.getSnapshot();
    expect(selectBodyCard(s, "fullBody")).toMatchObject({ kind: "live", headline: "jump up", accepted: "jump up", acceptedDiffers: false, tone: "good" });
    expect(selectBodyCard(s, "fullBody").probability).toBeCloseTo(0.9, 5);
    expect(selectReadiness(s, "fullBody")).toMatchObject({ applies: true, label: "READY", tone: "good", missingRegions: [] });
  });
  it("raw below the enter threshold: raw live, accepted none (raw/accepted distinction preserved)", async () => {
    const { runtime } = await simulate(bodyStream({ seed: 1, durationMs: 4000, ...FULL }), { backend: confident(4, 0.4) });
    expect(selectBodyCard(runtime.getSnapshot(), "fullBody")).toMatchObject({ kind: "live", headline: "clapping", accepted: null, detail: "accepted: none" });
  });
  it("upper-body-only input in Full Body: WAITING · NOT READY with missing regions and guidance", async () => {
    const { runtime } = await simulate(bodyStream({ seed: 2, durationMs: 3000, legConfidence: 0, hipConfidence: 0, dropoutRate: 0 }));
    const s = runtime.getSnapshot();
    const r = selectReadiness(s, "fullBody");
    expect(r).toMatchObject({ label: "NOT READY", tone: "bad", missingRegions: ["hips", "knees", "ankles", "root"], guidance: "Move back — lower body is outside the frame." });
    expect(selectBodyCard(s, "fullBody")).toMatchObject({ kind: "waiting", headline: "WAITING", detail: "Missing: hips, knees, ankles, root", probability: null });
  });
  it("acquiring shows ms progress toward READY; then clean-history progress in timesteps", async () => {
    const short = await simulate(bodyStream({ seed: 3, durationMs: 300, ...FULL }));
    const a = selectReadiness(short.runtime.getSnapshot(), "fullBody");
    expect(a).toMatchObject({ label: "ACQUIRING", progress: { unit: "ms", max: 400 } });
    expect(a.progress!.value).toBeGreaterThan(150);
    const mid = await simulate(bodyStream({ seed: 3, durationMs: 1500, ...FULL }));
    const m = mid.runtime.getSnapshot();
    expect(m.readiness.status).toBe("ready");
    // Fewer than 30 timesteps of session history → no full window yet → "collecting"/waiting, never a prediction.
    expect(selectBodyCard(m, "fullBody").kind).not.toBe("live");
  });
  it("Upper Body / Hands Only: Body OFF (capability), readiness not applicable", async () => {
    const { runtime } = await simulate(bodyStream({ seed: 1, durationMs: 3000, ...FULL }));
    const s = runtime.getSnapshot();
    expect(selectBodyCard(s, "upperBody")).toMatchObject({ kind: "off", headline: "OFF", detail: "Full Body required" });
    expect(selectBodyCard(s, "handsOnly")).toMatchObject({ kind: "off", headline: "OFF" });
    expect(selectReadiness(s, "upperBody")).toMatchObject({ applies: false });
  });
  it("readiness lost after a prediction: stale LAST RAW is never shown as current", async () => {
    const stream = [...bodyStream({ seed: 5, durationMs: 3500, ...FULL, sessionId: "x", startMs: 1000 }), ...bodyStream({ seed: 6, durationMs: 1500, legConfidence: 0, hipConfidence: 0, dropoutRate: 0, sessionId: "x", startMs: 4500 })];
    const { runtime } = await simulate(stream, { backend: confident(9, 0.9) });
    const s = runtime.getSnapshot();
    expect(s.rawStale).not.toBeNull();
    expect(selectBodyCard(s, "fullBody").kind).toBe("waiting");
    expect(bodyDistribution(s, false).state).toBe("stale");
  });
});

describe("Hand slot view-models (A / B / Pair semantics unchanged)", () => {
  it("two hands → A, B and the Pair HYPOTHESIS; no hands → status text, never no_gesture", async () => {
    const two = await simulate(bodyStream({ seed: 7, durationMs: 1500, hands: true, ...FULL }), { withHands: true });
    const slots = selectHandSlots(two.hands!.getSnapshot());
    expect(slots.map(s => s.slot)).toEqual(["handA", "handB", "pair"]);
    expect(slots.every(s => s.present)).toBe(true);
    expect(slots[2]).toMatchObject({ title: "PAIR", detail: "hypothesis · not routed", tone: "info" });
    expect(slots[0].label).toBe(two.hands!.getSnapshot().cycle!.handA.className);
    const none = await simulate(bodyStream({ seed: 7, durationMs: 1500, hands: false, ...FULL }), { withHands: true });
    const n = selectHandSlots(none.hands!.getSnapshot());
    expect(n.every(s => !s.present && s.label === null)).toBe(true);
    expect(n[0].detail).toBe("no hand input");
  });
});

describe("distributions", () => {
  it("all classes in FIXED order with top-1/top-2 ranks and accepted marker", async () => {
    const { runtime } = await simulate(bodyStream({ seed: 1, durationMs: 4000, ...FULL }), { backend: confident(9, 0.9) });
    const d = bodyDistribution(runtime.getSnapshot(), true);
    expect(d.state).toBe("live");
    expect(d.rows).toHaveLength(17);
    expect(d.rows.map(r => r.index)).toEqual([...Array(17).keys()]);
    expect(d.rows[9]).toMatchObject({ label: "jump up", rank: 1, accepted: true });
    expect(d.rows.filter(r => r.rank === 2)).toHaveLength(1);
    const empty = handDistribution(null, "not present");
    expect(empty).toMatchObject({ state: "empty", note: "not present" });
    expect(empty.rows.map(r => r.label)).toEqual(HAND_LABELS);
  });
  it("hand distribution mirrors the prediction's probabilities exactly", async () => {
    const two = await simulate(bodyStream({ seed: 7, durationMs: 1500, hands: true, ...FULL }), { withHands: true });
    const p = handPrediction(two.hands!.getSnapshot(), "pair")!;
    const d = handDistribution(p, "");
    expect(d.rows.map(r => r.probability)).toEqual(Array.from(p.probabilities));
    expect(d.rows.find(r => r.rank === 1)!.label).toBe(p.className);
  });
});

describe("tracking health + equality", () => {
  it("tracking health rounds values and maps state to a badge", () => {
    const h = selectTrackingHealth({ running: true, resolution: { width: 1280, height: 720 }, motion: null, metrics: { body: { fps: 20.6, latencyMs: 1, meanLatencyMs: 14.33 }, hands: { fps: 21.2, latencyMs: 1, meanLatencyMs: 8.81 }, backend: "GPU" }, renderFps: 59.6, error: null });
    expect(h).toMatchObject({ camera: "running", resolution: "1280×720", poseFps: 21, handFps: 21, renderFps: 60, poseLatencyMs: 14.3, badge: "STARTING" });
    expect(selectTrackingHealth({ running: false, resolution: null, motion: null, metrics: null, renderFps: 0, error: null })).toMatchObject({ badge: "OFF", poseFps: null, tone: "neutral" });
  });
  it("structural equality keeps unchanged view-models referentially stable", () => {
    expect(structurallyEqual({ a: [1, { b: "x" }] }, { a: [1, { b: "x" }] })).toBe(true);
    expect(structurallyEqual({ a: [1, 2] }, { a: [1, 3] })).toBe(false);
  });
});
