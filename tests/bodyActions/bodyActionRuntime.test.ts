import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { BodyActionRuntime, PREDICTION_HISTORY_LIMIT } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { BodyActionBackend, InferenceOutput } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { rawBody, rawFrame } from "../fixtures/raw";
import { CanonicalObservationBuffer } from "@/perception/adapters/CanonicalObservationBuffer";
import { summarizeBodyWindow } from "@/perception/bodyActions/model/windowDiagnostics";
import { CONSERVATIVE_DECISION_SETTINGS, DEFAULT_DECISION_SETTINGS } from "@/perception/bodyActions/model/decision";
const metadata = JSON.parse(readFileSync("assets/models/body-actions-v1/body_action_lstm_v1.metadata.json", "utf8"));
const output = (): InferenceOutput => ({ logits: Float32Array.from({ length: 17 }, (_, i) => i === 9 ? 9 : 0), dims: [1, 17], latencyMs: 3 });
const flush = async () => { for (let i = 0; i < 10; i++) await Promise.resolve(); };
function harness() {
  let now = 0;
  const backend = { initialize: vi.fn(async () => {}), run: vi.fn(async (input: Float32Array) => { expect(input.length).toBe(1920); return output(); }), dispose: vi.fn() } satisfies BodyActionBackend;
  const runtime = new BodyActionRuntime(() => backend, async () => metadata, () => now);
  // These tests exercise history / diagnostics plumbing under the conservative acceptance preset they were written
  // for; the responsive defaults and raw-vs-accepted independence are tested in "raw prediction vs accepted action".
  runtime.configure(CONSERVATIVE_DECISION_SETTINGS);
  const pipeline = new MotionPipeline();
  const feed = (count = 61, sessionId = "A", body = true, start = 0) => {
    for (let i = 0; i < count; i++) {
      now = start + i * 1000 / 30;
      const source = rawFrame(now, { sessionId, body: body ? rawBody() : null });
      runtime.push(pipeline.step(source).observation, source);
    }
  };
  return { runtime, backend, feed, setNow: (n: number) => { now = n; } };
}
describe("body action observer scheduling and failures", () => {
  it("loads independently, collects real history, then produces predictions", async () => {
    const h = harness(); await h.runtime.initialize();
    h.feed(18); h.runtime.tick();
    expect(h.runtime.getSnapshot().fillCount).toBe(9);
    expect(h.backend.run).not.toHaveBeenCalled();
    h.feed(); h.runtime.tick(); await flush();
    expect(h.backend.run.mock.calls[0][0]).toHaveLength(1920);
    expect(h.runtime.getSnapshot()).toMatchObject({ modelStatus: "ready", fillCount: 30, latencyMs: 3, completed: 1 });
    expect(h.runtime.getSnapshot().raw?.ranked[0].label).toBe("jump up");
    expect(h.runtime.getSnapshot().decision.detected).toBeNull();
  });
  it("drops opportunities while busy, never queues, and discards stale/session results", async () => {
    const h = harness(); await h.runtime.initialize();
    let resolve!: (x: InferenceOutput) => void;
    h.backend.run.mockImplementation(() => new Promise(r => { resolve = r; }));
    h.feed(); h.runtime.tick(); await flush();
    for (let i = 1; i <= 6; i++) { h.feed(1, "A", true, 2000 + i * 250); h.runtime.tick(); }
    expect(h.backend.run).toHaveBeenCalledTimes(1);
    expect(h.runtime.getSnapshot().counters.busySkipped).toBe(6);
    h.feed(1, "B", true, 4000); h.runtime.tick(); resolve(output()); await flush();
    expect(h.runtime.getSnapshot().raw).toBeNull(); expect(h.runtime.getSnapshot().fillCount).toBe(1);
    expect(h.runtime.getSnapshot().inFlight).toBe(false);
  });
  it("does not re-run the same temporal window", async () => {
    const h = harness(); await h.runtime.initialize(); h.feed(); h.runtime.tick(); await flush();
    h.setNow(2300); h.runtime.tick(); await flush();
    expect(h.backend.run).toHaveBeenCalledTimes(1);
  });
  it("preserves the original session grid anchor across a tracking stall", async () => {
    const h = harness(); await h.runtime.initialize(); h.feed(); h.runtime.tick(); await flush();
    h.setNow(3500); h.runtime.tick(); expect(h.runtime.getSnapshot().raw).toBeNull();
    h.feed(61, "A", true, 4001); h.runtime.tick(); await flush();
    expect(h.runtime.getSnapshot().sessionElapsedMs).toBe(6001);
    expect(h.runtime.getSnapshot().fillCount).toBe(30);
    expect(h.runtime.getSnapshot().raw).not.toBeNull();
  });
  it("expires an old accepted result while a slow worker is still busy", async () => {
    const h = harness(); await h.runtime.initialize(); h.runtime.configure({ confirmationCount: 1 });
    h.feed(); h.runtime.tick(); await flush(); expect(h.runtime.getSnapshot().decision.detected).not.toBeNull();
    let resolve!: (x: InferenceOutput) => void;
    h.backend.run.mockImplementation(() => new Promise(r => { resolve = r; }));
    h.feed(8, "A", true, 2050); h.runtime.tick(); await flush();
    h.feed(40, "A", true, 2300); h.runtime.tick();
    expect(h.runtime.getSnapshot().raw).toBeNull();
    expect(h.runtime.getSnapshot().decision.detected).toBeNull();
    resolve(output()); await flush();
    expect(h.runtime.getSnapshot().raw).toBeNull();
  });
  it("cadence selects every k-th unique grid window, independently of source frequency", async () => {
    const h = harness(); await h.runtime.initialize(); h.runtime.configure({}, 2); // 15/k ≤ 2 Hz → k = 8 → ends ≡ 0 mod 16
    expect(h.runtime.getSnapshot()).toMatchObject({ windowStep: 8, inferenceHz: 15 / 8 });
    h.feed(); h.runtime.tick(); await flush(); expect(h.backend.run).not.toHaveBeenCalled(); // newest end 60: no target ≥ 58 yet
    h.feed(4, "A", true, 2050); h.runtime.tick(); await flush(); // grid 64
    expect(h.backend.run).toHaveBeenCalledTimes(1); expect(h.runtime.getSnapshot().rawWindow?.endGridIndex).toBe(64);
    h.feed(8, "A", true, 2200); h.runtime.tick(); await flush(); expect(h.backend.run).toHaveBeenCalledTimes(1); // grid 72
    h.feed(8, "A", true, 2467); h.runtime.tick(); await flush(); // newest observation 2700 ms → grid 81 → end 80
    expect(h.backend.run).toHaveBeenCalledTimes(2); expect(h.runtime.getSnapshot().rawWindow?.endGridIndex).toBe(80);
    expect(h.runtime.getSnapshot().counters.rateLimited).toBeGreaterThan(0);
  });
  it("a single-frame body dropout keeps raw; sustained absence, camera stop and stalls clear it with a reason", async () => {
    const h = harness(); await h.runtime.initialize(); h.feed(); h.runtime.tick(); await flush();
    const raw = h.runtime.getSnapshot().raw; expect(raw).not.toBeNull();
    h.feed(1, "A", false, 2067); h.runtime.tick(); await flush();
    expect(h.runtime.getSnapshot().raw).toBe(raw);
    expect(h.runtime.getSnapshot().inputStatus).toBe("Latest model timestep missing");
    expect(h.runtime.getSnapshot().counters.trackingInvalid).toBe(1);
    h.feed(15, "A", false, 2100); h.runtime.tick();
    expect(h.runtime.getSnapshot()).toMatchObject({ raw: null, lastRawClear: { reason: "body_unavailable" } });
    h.feed(61, "B", true, 3000); h.runtime.tick(); await flush(); expect(h.runtime.getSnapshot().raw).not.toBeNull();
    h.runtime.tick(false);
    expect(h.runtime.getSnapshot()).toMatchObject({ raw: null, inputStatus: "Camera stopped", lastRawClear: { reason: "camera_stopped" } });
    h.feed(61, "C", true, 6000); h.runtime.tick(); await flush(); expect(h.runtime.getSnapshot().raw).not.toBeNull();
    h.setNow(9500); h.runtime.tick(); expect(h.runtime.getSnapshot().lastRawClear?.reason).toBe("tracking_stale");
    expect(h.runtime.getSnapshot().counters.rawClearsByReason).toEqual({ body_unavailable: 1, camera_stopped: 1, tracking_stale: 1, session_reset: 0, raw_expired: 0, inference_failed: 0, observation_rejected: 0 });
  });
  it("rejects a window with insufficient scale samples without inference", async () => {
    // 2 s without a body then one frame: the readiness gate blocks it before preprocessing is even consulted.
    const h = harness(); await h.runtime.initialize(); h.feed(60, "A", false); h.feed(1, "A", true, 2000); h.runtime.tick();
    expect(h.runtime.getSnapshot().inputStatus).toMatch(/Waiting for full body/);
    expect(h.runtime.getSnapshot().lastWindow).toMatchObject({ status: "blocked_not_ready", usable: false, gate: { allowed: false, blockedReason: "body_not_ready" } });
    expect(h.backend.run).not.toHaveBeenCalled();
  });
  it.each(["throw", "nan", "shape"])("exposes inference failure %s without throwing into observation producers", async kind => {
    const h = harness(); await h.runtime.initialize();
    h.backend.run.mockImplementation(async () => {
      if (kind === "throw") throw new Error("WASM failed");
      return kind === "nan" ? { ...output(), logits: new Float32Array(17).fill(NaN) } : { ...output(), dims: [17] };
    });
    h.feed(); expect(() => h.runtime.tick()).not.toThrow(); await flush();
    expect(h.runtime.getSnapshot().modelStatus).toBe("error"); expect(h.runtime.getSnapshot().raw).toBeNull();
    expect(h.backend.dispose).toHaveBeenCalled();
  });
  it.each(["fetch", "compatibility", "initialize"])("reports %s initialization failure and can retry", async kind => {
    const h = harness();
    let bad = true;
    const runtime = new BodyActionRuntime(() => ({ ...h.backend, initialize: async () => { if (bad && kind === "initialize") throw new Error("WASM initialization failed"); } }), async () => {
      if (bad && kind === "fetch") throw new Error("Metadata fetch failed");
      return bad && kind === "compatibility" ? { ...metadata, modelStride: 9 } : metadata;
    });
    await runtime.initialize(); expect(runtime.getSnapshot().modelStatus).toBe("error");
    bad = false; await runtime.initialize(); expect(runtime.getSnapshot().modelStatus).toBe("ready");
    runtime.dispose();
  });
  it("dispose cancels late loading and tolerates React effect restart", async () => {
    const h = harness(); let resolve!: (v: unknown) => void;
    const runtime = new BodyActionRuntime(() => h.backend, () => new Promise(r => { resolve = r; }));
    const first = runtime.initialize(); runtime.dispose(); resolve(metadata); await first;
    expect(h.backend.initialize).not.toHaveBeenCalled();
    const second = runtime.initialize(); resolve(metadata); await second; expect(runtime.getSnapshot().modelStatus).toBe("ready");
  });
});

describe("raw prediction history", () => {
  async function ready() {
    const h = harness();
    await h.runtime.initialize(); h.feed(); h.runtime.tick(); await flush();
    const next = async () => {
      h.feed(9, "A", true, h.runtime.getSnapshot().sessionElapsedMs + 1000 / 30);
      h.runtime.tick(); await flush();
    };
    return { ...h, next };
  }

  it("records raw Top-5, no-action and the corresponding window diagnostics at completion", async () => {
    const h = await ready();
    const s = h.runtime.getSnapshot(), entry = s.predictionHistory[0];
    expect(entry).toMatchObject({ id: 1, sessionId: "A", timestampMs: 2000, detected: null,
      fillCount: 30, rootTimesteps: 30, latestObservation: "valid body", latencyMs: 3 });
    expect(entry.top5).toEqual(s.raw!.ranked.slice(0, 5));
    expect(entry.top5).toHaveLength(5);
    expect(entry.decisionDiagnostics).toMatchObject({ rawTop1: entry.top5[0], detectedAction: null,
      candidateCount: 1, requiredCandidateCount: 3, enterThreshold: .85, enterThresholdPassed: true,
      decisionReason: "candidate_started", lastReset: { reason: "session_reset" } });
    expect(entry.validTimesteps).toEqual(Array(30).fill(true));
    expect(Object.values(entry.modelInput.joints).every(j => j.validTimesteps === 30)).toBe(true);
    expect(entry.modelInput.root.validTimesteps).toBe(entry.rootTimesteps);
    expect(entry.sourceSnapshot?.timestampMs).toBe(2000);
    expect(entry.top5[0]).not.toBe(s.raw!.ranked[0]);
    const capturedTop5 = structuredClone(entry.top5);
    await h.next(); await h.next();
    expect(h.runtime.getSnapshot().predictionHistory[0].detected?.label).toBe("jump up");
    expect(h.runtime.getSnapshot().predictionHistory[0].decisionDiagnostics).toMatchObject({
      detectedAction: h.runtime.getSnapshot().decision.detected, candidateCount: 3, decisionReason: "candidate_confirmed",
    });
    expect(entry.decisionDiagnostics.candidateCount).toBe(1);
    expect(entry.detected).toBeNull();
    expect(entry.top5).toEqual(capturedTop5);
  });

  it("records the exact submitted window despite newer source changes while inference runs", async () => {
    const h = harness(); await h.runtime.initialize();
    let resolve!: (value: InferenceOutput) => void;
    h.backend.run.mockImplementationOnce(() => new Promise(r => { resolve = r; }));
    const pipeline = new MotionPipeline(), reference = new CanonicalObservationBuffer();
    for (let i = 0; i <= 60; i++) {
      const body = rawBody();
      // Full body stays valid (the readiness gate only lets clean windows through); the left ankle's IMAGE position
      // leaves the frame — a source diagnostic that never feeds the model.
      body.keypoints.leftAnkle.image.y = i <= 24 ? .9 : 1.2;
      const source = rawFrame(i * 1000 / 30, { sessionId: "A", body });
      const observation = pipeline.step(source).observation;
      reference.push(observation); h.setNow(source.timestamp); h.runtime.push(observation, source);
    }
    const expected = summarizeBodyWindow(reference.bodyWindow({ length: 30, stride: 2 })!);
    h.runtime.tick(); await flush();
    h.feed(9, "A", true, 2033); // newer full-validity observations arrive before ONNX finishes
    resolve(output()); await flush();
    const entry = h.runtime.getSnapshot().predictionHistory[0];
    expect(entry.modelInput).toEqual(expected);
    expect(entry.modelInput.joints.leftAnkle.validTimesteps).toBe(30);
    expect(entry.sourceSnapshot?.joints.leftAnkle.inFrame).toBe(false);
    expect(entry.sourceSnapshot?.timestampMs).toBe(2000);
    const saved = structuredClone(entry);
    h.feed(61, "A", true, 2400); h.runtime.tick(); await flush();
    expect(h.runtime.getSnapshot().predictionHistory[0].sourceSnapshot?.joints.leftAnkle.inFrame).toBe(true);
    expect(entry).toEqual(saved);
  });

  it("history explains evidence resets between otherwise consecutive recorded inferences", async () => {
    const h = await ready();
    h.feed(20, "A", false, 2034); h.runtime.tick(); // sustained absence (≥ 500 ms) — a single dropout would not reset
    h.feed(61, "A", true, 2700); h.runtime.tick(); await flush();
    const entries = h.runtime.getSnapshot().predictionHistory;
    expect(entries).toHaveLength(2);
    expect(entries[0].decisionDiagnostics).toMatchObject({ candidateCount: 1, detectedAction: null,
      decisionReason: "candidate_started", lastReset: { atMs: 2034 + 19 * 1000 / 30, reason: "body_unavailable" } });
    expect(entries[1].decisionDiagnostics.lastReset?.reason).toBe("session_reset");
    h.runtime.configure({ enterConfidence: .95 }); await h.next();
    expect(h.runtime.getSnapshot().predictionHistory[0].decisionDiagnostics).toMatchObject({
      enterThreshold: .95, lastReset: { reason: "settings_changed" },
    });
    expect(entries[0].decisionDiagnostics.enterThreshold).toBe(.85);
  });

  it("retains only the newest 120 inferences in reverse chronological order", async () => {
    const h = await ready();
    for (let i = 0; i < PREDICTION_HISTORY_LIMIT + 5; i++) await h.next();
    const s = h.runtime.getSnapshot();
    expect(s.predictionHistory).toHaveLength(120);
    expect(s.predictionHistory[0].id).toBe(s.completed);
    expect(s.predictionHistory.at(-1)!.id).toBe(s.completed - 119);
    expect(s.predictionHistory.every((entry, i, entries) => !i || entry.timestampMs < entries[i - 1].timestampMs)).toBe(true);
  });

  it("pauses only history, lets inference and decisions continue, then resumes without backfill", async () => {
    const h = await ready();
    h.runtime.setPredictionHistoryPaused(true);
    const frozen = h.runtime.getSnapshot().predictionHistory;
    await h.next(); await h.next();
    expect(h.runtime.getSnapshot().predictionHistory).toBe(frozen);
    expect(h.runtime.getSnapshot().completed).toBe(3);
    expect(h.runtime.getSnapshot().decision.detected?.label).toBe("jump up");
    expect(h.backend.run).toHaveBeenCalledTimes(3);
    h.runtime.setPredictionHistoryPaused(false); await h.next();
    expect(h.runtime.getSnapshot().predictionHistory.map(entry => entry.id)).toEqual([4, 1]);
  });

  it("Clear History changes no other state or temporal history, including when paused", async () => {
    const h = await ready(); await h.next(); await h.next();
    h.runtime.setPredictionHistoryPaused(true);
    const before = h.runtime.getSnapshot();
    h.runtime.clearPredictionHistory();
    expect(h.runtime.getSnapshot()).toEqual({ ...before, predictionHistory: [] });
    expect(h.backend.dispose).not.toHaveBeenCalled();
    expect(h.backend.initialize).toHaveBeenCalledTimes(1);
    await h.next();
    expect(h.runtime.getSnapshot().fillCount).toBe(30);
    expect(h.runtime.getSnapshot().completed).toBe(4);
    expect(h.runtime.getSnapshot().predictionHistory).toEqual([]);
    h.runtime.setPredictionHistoryPaused(false); await h.next();
    expect(h.runtime.getSnapshot().predictionHistory.map(entry => entry.id)).toEqual([5]);
  });

  it("checks pause on completion, even if inference was already in flight", async () => {
    const h = await ready();
    let resolve!: (value: InferenceOutput) => void;
    h.backend.run.mockImplementation(() => new Promise(r => { resolve = r; }));
    await h.next();
    h.runtime.setPredictionHistoryPaused(true);
    resolve(output()); await flush();
    expect(h.runtime.getSnapshot().completed).toBe(2);
    expect(h.runtime.getSnapshot().predictionHistory.map(entry => entry.id)).toEqual([1]);
  });

  it("does not append on tracking updates and preserves recordings across stop/session reset", async () => {
    const h = await ready();
    const captured = h.runtime.getSnapshot().predictionHistory;
    h.feed(1, "A", true, 2033); h.runtime.tick(); await flush();
    expect(h.runtime.getSnapshot().predictionHistory).toBe(captured);
    h.runtime.resetInput();
    expect(h.runtime.getSnapshot().predictionHistory).toBe(captured);
    h.feed(61, "B", true, 4000); h.runtime.tick(); await flush();
    expect(h.runtime.getSnapshot().predictionHistory.map(entry => entry.sessionId)).toEqual(["B", "A"]);
  });
});

describe("raw prediction vs accepted action", () => {
  const confident = (cls: number, p: number): InferenceOutput => {
    // logits giving probability ≈ p for `cls` among 17 classes
    const other = Math.log((1 - p) / 16), top = Math.log(p);
    return { logits: Float32Array.from({ length: 17 }, (_, i) => (i === cls ? top : other)), dims: [1, 17], latencyMs: 2 };
  };
  it("raw top-1 updates on EVERY inference even when nothing is accepted (conservative policy)", async () => {
    const h = harness(); await h.runtime.initialize();
    h.backend.run.mockImplementation(async () => confident(4, 0.43));
    h.feed(); h.runtime.tick(); await flush();
    let s = h.runtime.getSnapshot();
    expect(s.raw?.ranked[0]).toMatchObject({ index: 4 });
    expect(s.raw!.ranked[0].probability).toBeCloseTo(0.43, 5);
    expect(s.decision.detected).toBeNull();               // below enter confidence: raw survives, accepted is none
    expect(s.rawReceivedAt).not.toBeNull();
    h.backend.run.mockImplementation(async () => confident(7, 0.97));
    h.feed(3, "A", true, 2100); h.runtime.tick(); await flush();
    s = h.runtime.getSnapshot();
    expect(s.raw?.ranked[0].index).toBe(7);                // raw switches immediately…
    expect(s.decision.detected).toBeNull();               // …while the policy still waits for 3 confirmations
  });
  it("responsive defaults: every unique window (15 Hz) and acceptance on the first confident prediction", async () => {
    let now = 0;
    const backend = { initialize: vi.fn(async () => {}), run: vi.fn(async () => confident(9, 0.7)), dispose: vi.fn() } satisfies BodyActionBackend;
    const runtime = new BodyActionRuntime(() => backend, async () => metadata, () => now);
    expect(runtime.getSnapshot().settings).toEqual(DEFAULT_DECISION_SETTINGS);
    expect(runtime.getSnapshot()).toMatchObject({ inferenceHz: 15, windowStep: 1 });
    await runtime.initialize();
    const pipeline = new MotionPipeline();
    for (let i = 0; i < 61; i++) { now = i * 1000 / 30; const src = rawFrame(now, { sessionId: "A", body: rawBody() }); runtime.push(pipeline.step(src).observation, src); }
    runtime.tick(); await flush();
    const s = runtime.getSnapshot();
    expect(s.decision.detected?.index).toBe(9);
    expect(s.timings).toMatchObject({ inferenceMs: 2 });
    expect(s.timings!.encodeMs).toBeGreaterThanOrEqual(0);
    expect(s.observationHz).toBeGreaterThan(25);
    expect(() => runtime.configure({}, 16)).toThrow(/1–15 Hz/);
    expect(() => runtime.configure({}, 15)).not.toThrow();
  });
});
