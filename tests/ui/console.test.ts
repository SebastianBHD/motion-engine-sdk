/** Developer console: bounded store, pause/clear/verbose, and the passive logging policy on real runtimes. */
import { describe, expect, it } from "vitest";
import { ConsoleStore, type ConsoleEntry } from "@/ui/console/ConsoleStore";
import type { BodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import { bodyStream } from "../fixtures/bodyStream";
import { simulate } from "../bodyActions/bodySimulation";

const FULL = { flickeringLegs: false, dropoutRate: 0 } as const;
const constant = (cls: number): BodyActionBackend => ({ initialize: async () => {}, dispose() {}, run: async () => ({ logits: Float32Array.from({ length: 17 }, (_, i) => (i === cls ? 8 : 0)), dims: [1, 17], latencyMs: 1 }) });
const of = (entries: readonly ConsoleEntry[], category: string, source?: string) => entries.filter(e => e.category === category && (!source || e.source === source));

describe("ConsoleStore", () => {
  it("is bounded: oldest entries are evicted and counted", () => {
    const c = new ConsoleStore(5);
    for (let i = 0; i < 12; i++) c.append({ category: "tracking", source: "tracking", summary: `e${i}` });
    const s = c.getSnapshot();
    expect(s.entries.map(e => e.summary)).toEqual(["e7", "e8", "e9", "e10", "e11"]);
    expect(s.evicted).toBe(7);
  });
  it("pause stops recording (counting dropped events); resume continues; clear empties", () => {
    const c = new ConsoleStore(100);
    c.append({ category: "model", source: "body", summary: "a" });
    c.setPaused(true);
    c.append({ category: "model", source: "body", summary: "b" });
    c.append({ category: "model", source: "body", summary: "c" });
    expect(c.getSnapshot()).toMatchObject({ paused: true, droppedWhilePaused: 2 });
    expect(c.getSnapshot().entries.map(e => e.summary)).toEqual(["a"]);
    c.setPaused(false);
    c.append({ category: "model", source: "body", summary: "d" });
    expect(c.getSnapshot().entries.map(e => e.summary)).toEqual(["a", "d"]);
    c.clear();
    expect(c.getSnapshot()).toMatchObject({ entries: [], droppedWhilePaused: 0, evicted: 0 });
  });
});

describe("runtime logger policy", () => {
  it("default: logs Body top-1 CHANGES (not every inference); verbose logs every inference", async () => {
    const stream = bodyStream({ seed: 1, durationMs: 4000, ...FULL });
    const quiet = new ConsoleStore(), loud = new ConsoleStore();
    loud.setVerbose(true);
    const a = await simulate(stream, { backend: constant(9), logTo: quiet });
    await simulate(stream, { backend: constant(9), logTo: loud });
    const inferences = a.runtime.getSnapshot().completed;
    expect(inferences).toBeGreaterThan(20);
    const q = of(quiet.getSnapshot().entries, "prediction", "body");
    expect(q).toHaveLength(1); // constant top-1 → logged once (with the accepted transition)
    expect(q[0].summary).toBe("accepted → jump up · raw: jump up 99.5%");
    expect(q[0].details?.kind).toBe("bodyPrediction"); // superseded Prediction History: full per-inference detail
    expect(of(loud.getSnapshot().entries, "prediction", "body")).toHaveLength(inferences);
  });
  it("logs readiness transitions with missing joints, blocked windows (once per reason) and inference resuming", async () => {
    const c = new ConsoleStore();
    // 2.5 s of upper-body-only input (long enough for full windows to exist and be blocked), then full body.
    const stream = [...bodyStream({ seed: 2, durationMs: 2500, legConfidence: 0, hipConfidence: 0, dropoutRate: 0, sessionId: "p", startMs: 1000 }),
      ...bodyStream({ seed: 3, durationMs: 3500, ...FULL, sessionId: "p", startMs: 3500 })];
    await simulate(stream, { logTo: c });
    const e = c.getSnapshot().entries;
    const readiness = of(e, "readiness", "body").map(x => x.summary);
    expect(readiness).toContain("acquiring → ready");
    expect(readiness).toContain("clean full-body window · inference resumed");
    const warnings = of(e, "warning", "body").map(x => x.summary);
    expect(warnings.some(w => w.startsWith("window not submitted · body not ready"))).toBe(true);
    expect(warnings.some(w => w.startsWith("window not submitted · incomplete full-body history"))).toBe(true);
    expect(warnings.length).toBeLessThan(6); // not one warning per blocked window
  });
  it("logs tracking-mode changes and Hand A / B / Pair predictions with details", async () => {
    const c = new ConsoleStore();
    await simulate(bodyStream({ seed: 4, durationMs: 3000, hands: true, ...FULL }), { withHands: true, logTo: c, modeChanges: [{ at: 2500, mode: "upperBody" }] });
    const e = c.getSnapshot().entries;
    expect(e.some(x => x.category === "tracking" && x.summary === "tracking mode → Upper Body")).toBe(true);
    for (const src of ["handA", "handB", "pair"] as const) expect(of(e, "prediction", src).length).toBeGreaterThan(0);
    expect(of(e, "prediction", "pair")[0].summary).toMatch(/· hypothesis$/);
    expect(of(e, "prediction", "handA")[0].details?.kind).toBe("handPrediction");
  });
  it("is passive: attaching the logger changes no Body/Hand result", async () => {
    const stream = bodyStream({ seed: 9, durationMs: 4000, hands: true, ...FULL });
    const [plain, logged] = await Promise.all([simulate(stream, { withHands: true }), simulate(stream, { withHands: true, logTo: Object.assign(new ConsoleStore(), {}) })]);
    const strip = (r: typeof plain) => r.records.map(w => [w.id.key, w.status, w.tensorHash, w.logits]);
    expect(strip(logged)).toEqual(strip(plain));
    expect(logged.handInputs).toEqual(plain.handInputs);
    expect(logged.runtime.getSnapshot().counters).toEqual(plain.runtime.getSnapshot().counters);
  });
});
