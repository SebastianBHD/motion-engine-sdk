/**
 * Hand Gesture MLP V1 browser runtime: metadata contract, stable softmax / prediction, the live runtime (fake backend +
 * fake clock: zero-hand handling, masks, cadence, latest-frame-wins, stale results, errors) and the worker-client
 * protocol (fake Worker). The real model is exercised separately (research/hand-gestures/training/test_hand_gesture_onnx_runtime.py).
 */
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { canonicalHand2DFromRawFrame } from "@/perception/adapters/runtimeHand2DAdapter";
import { canonicalHand2DFrame } from "@/perception/canonical/canonicalHand2D";
import { HAND_GESTURES_V1_LABELS } from "@/perception/handGestures/model/contract";
import { handGestureMetadataProblems, parseHandGestureMetadata } from "@/perception/handGestures/model/metadata";
import { buildHandGesturePrediction, rankHandGestures, stableSoftmax, summarizeHandGestureInput } from "@/perception/handGestures/model/prediction";
import { buildHandGestureStaticFeatures } from "@/perception/handGestures/model/hand2DFeatures";
import { type HandGestureBackend, type HandGestureInferenceOutput, OnnxHandGestureBackend, type WorkerLike } from "@/perception/handGestures/runtime/OnnxHandGestureBackend";
import { HandGestureRuntime, MAX_RESULT_AGE_MS } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { RawHand, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";

const HAND_URLS = { workerUrl: "https://test/workers/hand-gesture.worker.mjs", modelUrl: "https://test/models/hand.onnx" };

const META_PATH = path.join(__dirname, "../../assets/models/hand-gestures/hand_gesture_mlp_v2.1.metadata.json");
const META = JSON.parse(readFileSync(META_PATH, "utf8"));
const clone = <T>(v: T): T => JSON.parse(JSON.stringify(v)) as T;
const REAL = readdirSync(path.join(__dirname, "../fixtures/tracker-frames")).filter((f) => f.endsWith(".raw.json")).sort()
  .map((f) => JSON.parse(readFileSync(path.join(__dirname, "../fixtures/tracker-frames", f), "utf8")) as RawTrackingFrame);

function frame(hands: RawHand[], frameIndex: number, sessionId = "s1"): RawTrackingFrame {
  return { ...clone(REAL[0]), hands: clone(hands), frameIndex, timestamp: frameIndex * 33, sessionId };
}
function shifted(hand: RawHand, dx: number): RawHand {
  const h = clone(hand);
  for (const k of Object.values(h.keypoints)) k.image = { x: k.image.x + dx, y: k.image.y };
  return h;
}
const ONE = REAL[0].hands[0];
const TWO = [ONE, shifted(REAL[1].hands[0], 0.3)];

// --------------------------------------------------------------------------------------------- metadata contract

describe("model metadata contract", () => {
  it("the shipped sidecar is compatible (17 classes in contract order, F = 92, embedded normalization)", () => {
    const m = parseHandGestureMetadata(META);
    expect(m.classes).toEqual([...HAND_GESTURES_V1_LABELS]);
    expect(m.input.shape).toEqual(["B", 92]);
    expect(m.output.shape).toEqual(["B", 17]);
    expect(m.normalizationEmbedded).toBe(true);
  });

  it("fails loudly on every incompatibility", () => {
    const bad = (patch: (m: Record<string, any>) => void, re: RegExp) => { // eslint-disable-line @typescript-eslint/no-explicit-any
      const m = clone(META);
      patch(m);
      expect(handGestureMetadataProblems(m).join("|")).toMatch(re);
      expect(() => parseHandGestureMetadata(m)).toThrow(/Incompatible hand gesture model/);
    };
    bad((m) => (m.input.shape = ["B", 91]), /input shape/);
    bad((m) => (m.output.shape = ["B", 16]), /output shape/);
    bad((m) => ([m.classes[1], m.classes[2]] = [m.classes[2], m.classes[1]]), /class names/);
    bad((m) => m.classes.pop(), /class names/);
    bad((m) => (m.normalizationEmbedded = false), /normalizationEmbedded/);
    bad((m) => (m.dataset.contracts.hand2DPreprocessingVersion = 2), /hand2DPreprocessingVersion/);
    bad((m) => (m.dataset.contracts.handGestureFeaturesVersion = 2), /handGestureFeaturesVersion/);
    bad((m) => (m.classesVersion = 2), /classes version/);
    bad((m) => (m.onnxSha256 = "abc"), /onnxSha256/);
    bad((m) => (m.model = "other"), /model must be/);
  });

  it("no double normalization: embedded normalization is REQUIRED, and the runtime never reads the sidecar statistics", () => {
    expect(META.normalizationEmbedded).toBe(true);
    expect(Array.isArray(META.normalization?.mean)).toBe(true); // present in the sidecar for documentation only
    const runtimeSources = ["src/perception/handGestures/runtime/HandGestureRuntime.ts", "src/perception/handGestures/runtime/OnnxHandGestureBackend.ts", "src/perception/handGestures/model/metadata.ts", "src/perception/handGestures/model/prediction.ts"]
      .map((f) => readFileSync(path.join(__dirname, "../..", f), "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, ""));
    for (const src of runtimeSources) expect(src).not.toMatch(/\.normalization\b|\.mean\b|\.std\b/);
  });
});

describe("real-model smoke fixture (consumed by research/hand-gestures/training/test_hand_gesture_onnx_runtime.py)", () => {
  it("runtime F = 92 of the recorded webcam frames is reproduced byte-for-byte", () => {
    // Regenerate: ML_FIXTURES_UPDATE=1 npx vitest run tests/handGestures/handGestureRuntime.test.ts
    const names = readdirSync(path.join(__dirname, "../fixtures/tracker-frames")).filter((f) => f.endsWith(".raw.json")).sort();
    const cases = [
      ...names.map((n, i) => ({ name: n.replace(".raw.json", ""), raw: REAL[i] })),
      { name: "two-hands-synthetic", raw: frame(TWO, 1) },
    ].map(({ name, raw }) => {
      const f = buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(raw)).features;
      return { name, input: summarizeHandGestureInput(f), features: Array.from(f) };
    });
    const file = path.join(__dirname, "../fixtures/hand-gestures/runtime-features.json");
    const content = JSON.stringify({ description: "RawTrackingFrame → canonicalHand2DFromRawFrame → buildHandGestureStaticFeatures (raw F = 92)", cases }, null, 1) + "\n";
    if (process.env.ML_FIXTURES_UPDATE === "1" || !existsSync(file)) writeFileSync(file, content);
    expect(readFileSync(file, "utf8")).toBe(content);
  });
});

// --------------------------------------------------------------------------------------------- softmax / prediction

describe("stable softmax and prediction", () => {
  it("is finite for extreme logits, sums to 1, preserves order", () => {
    const logits = new Float32Array(17).map((_, i) => 900 - 37 * i);
    logits[5] = 1000;
    const p = stableSoftmax(logits);
    expect(p.every(Number.isFinite)).toBe(true);
    expect(Math.abs(p.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(1e-5);
    expect(rankHandGestures(p)[0].classId).toBe(5);
    const r = rankHandGestures(stableSoftmax(Float32Array.from({ length: 17 }, (_, i) => -i)));
    expect(r.map((x) => x.classId)).toEqual(Array.from({ length: 17 }, (_, i) => i));
    expect(() => stableSoftmax([1, Number.NaN])).toThrow();
    expect(() => stableSoftmax([])).toThrow();
  });

  it("builds the prediction contract (top-1, top-2, margin, all 17 ranked)", () => {
    const logits = new Float32Array(17);
    logits[1] = 3;
    logits[7] = 2;
    const input = summarizeHandGestureInput(buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(frame([ONE], 1))).features);
    const pred = buildHandGesturePrediction({ logits, dims: [1, 17], timestampMs: 5, frameIndex: 1, sessionId: "s", input, timings: { featureMs: 0.1, roundTripMs: 1, inferenceMs: 0.5, totalMs: 1.1 } });
    expect(pred.className).toBe(HAND_GESTURES_V1_LABELS[1]);
    expect(pred.second.classId).toBe(7);
    expect(pred.margin).toBeCloseTo(pred.confidence - pred.second.probability, 7);
    expect(pred.ranked).toHaveLength(17);
    expect(pred.probabilities).toBeInstanceOf(Float32Array);
    expect(() => buildHandGesturePrediction({ logits, dims: [17], timestampMs: 0, frameIndex: 0, sessionId: "s", input, timings: pred.timings })).toThrow(/\[1, 17\]/);
    expect(() => buildHandGesturePrediction({ logits: new Float32Array(16), dims: [1, 16], timestampMs: 0, frameIndex: 0, sessionId: "s", input, timings: pred.timings })).toThrow();
  });

  it("input summary reads the masks of the vector actually sent", () => {
    const one = summarizeHandGestureInput(buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(frame([ONE], 1))).features);
    expect(one).toEqual({ handCount: 1, slotAMask: 1, slotBMask: 0, pairMask: 0, finite: true });
    const two = summarizeHandGestureInput(buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(frame(TWO, 1))).features);
    expect(two).toEqual({ handCount: 2, slotAMask: 1, slotBMask: 1, pairMask: 1, finite: true });
    expect(() => summarizeHandGestureInput(new Float32Array(91))).toThrow();
  });
});

// --------------------------------------------------------------------------------------------- runtime

class FakeBackend implements HandGestureBackend {
  alive = true;
  inits = 0;
  inputs: Float32Array[] = [];
  batches: number[] = [];
  pending: { batch: number; resolve: (o: HandGestureInferenceOutput) => void; reject: (e: Error) => void }[] = [];
  async initialize() {
    this.inits++;
    return { backend: "fake", inputShape: ["B", "92"], outputShape: ["B", "17"] };
  }
  run(input: Float32Array, batch = 1) {
    this.inputs.push(new Float32Array(input));
    this.batches.push(batch);
    return new Promise<HandGestureInferenceOutput>((resolve, reject) => this.pending.push({ batch, resolve, reject }));
  }
  /** Replies to the oldest request; row i gets top class tops[i] (default: 1 for every row). */
  reply(...tops: number[]) {
    const p = this.pending.shift()!;
    const logits = new Float32Array(p.batch * 17);
    for (let i = 0; i < p.batch; i++) logits[i * 17 + (tops[i] ?? tops[0] ?? 1)] = 5;
    p.resolve({ logits, dims: [p.batch, 17], inferenceMs: 0.2 });
  }
  dispose() {
    this.alive = false;
  }
}

async function setup(metadata: unknown = META) {
  let t = 1000;
  const backend = new FakeBackend();
  let factoryCalls = 0;
  const rt = new HandGestureRuntime(() => { factoryCalls++; return backend; }, async () => clone(metadata), () => t);
  await rt.initialize();
  return { rt, backend, advance: (ms: number) => (t += ms), factoryCalls: () => factoryCalls };
}
const flush = () => new Promise((r) => setTimeout(r, 0));
/** tick() starts inference in a microtask (like the body runtime): let it run before inspecting. */
const step = async (rt: HandGestureRuntime, cameraActive = true) => {
  rt.tick(cameraActive);
  await flush();
};

describe("HandGestureRuntime", () => {
  it("loads the model once (initialize is idempotent) and reports ready", async () => {
    const { rt, backend, factoryCalls } = await setup();
    await rt.initialize();
    expect(rt.getSnapshot().modelStatus).toBe("ready");
    expect([backend.inits, factoryCalls()]).toEqual([1, 1]);
  });

  it("incompatible metadata → model error, no backend created", async () => {
    const m = clone(META);
    m.input.shape = ["B", 91];
    const { rt, factoryCalls } = await setup(m);
    expect(rt.getSnapshot().modelStatus).toBe("error");
    expect(rt.getSnapshot().error).toMatch(/input shape/);
    expect(factoryCalls()).toBe(0);
  });

  it("zero valid hands: the model is NOT called and nothing becomes the background class", async () => {
    const { rt, backend, advance } = await setup();
    rt.push(frame([], 1));
    await step(rt);
    expect(backend.inputs).toHaveLength(0);
    const s = rt.getSnapshot();
    expect(s.inputStatus).toBe("noHandInput");
    expect(s.cycle).toBeNull();
    expect(s.noHandTicks).toBe(1);
    const broken = clone(ONE);
    broken.keypoints.indexTip.imageFinite = false; // invalid hand only
    advance(100);
    rt.push(frame([broken], 2));
    await step(rt);
    expect(backend.inputs).toHaveLength(0);
    expect(rt.getSnapshot().input?.invalidReasons).toEqual(["nonFinite"]);
  });

  it("one hand: ONE single-hand inference (batch 1) of exactly the production R1 vector; pair not applicable", async () => {
    const { rt, backend } = await setup();
    const raw = frame([ONE], 1);
    rt.push(raw);
    await step(rt);
    expect(backend.batches).toEqual([1]);
    expect(Array.from(backend.inputs[0])).toEqual(Array.from(buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(raw)).features));
    backend.reply(4);
    await flush();
    const c = rt.getSnapshot().cycle!;
    expect(c.batchSize).toBe(1);
    expect(c.handA.classId).toBe(4);
    expect(c.handA.input).toMatchObject({ handCount: 1, slotAMask: 1, slotBMask: 0, pairMask: 0 });
    expect([c.handB, c.pair]).toEqual([null, null]);
    expect(c.timings.totalMs).toBeGreaterThanOrEqual(0);
    expect(rt.getSnapshot().completed).toBe(1);
  });

  it("two hands: ONE batched call [3, 92] = A alone, B alone, A + B — each through the production CanonicalHand2D + R1 path", async () => {
    const { rt, backend } = await setup();
    const raw = frame(TWO, 1);
    rt.push(raw);
    await step(rt);
    expect(backend.batches).toEqual([3]);
    const sent = backend.inputs[0];
    expect(sent).toHaveLength(3 * 92);
    const full = canonicalHand2DFromRawFrame(raw);
    const pairBuilt = buildHandGestureStaticFeatures(full);
    const [ia, ib] = pairBuilt.slotHandIndices as [number, number];
    const aloneF = (i: number) => buildHandGestureStaticFeatures(canonicalHand2DFrame("x", [full.hands[i]])).features;
    const rows = [0, 1, 2].map((r) => Array.from(sent.subarray(r * 92, (r + 1) * 92)));
    expect(rows[0]).toEqual(Array.from(aloneF(ia)));                 // Hand A alone (normal one-hand R1)
    expect(rows[1]).toEqual(Array.from(aloneF(ib)));                 // Hand B alone, re-slotted to slot A by R1
    expect(rows[2]).toEqual(Array.from(pairBuilt.features));         // canonical pair frame
    expect(summarizeHandGestureInput(sent.subarray(0, 92))).toMatchObject({ slotAMask: 1, slotBMask: 0, pairMask: 0 });
    expect(summarizeHandGestureInput(sent.subarray(92, 184))).toMatchObject({ slotAMask: 1, slotBMask: 0, pairMask: 0 });
    expect(summarizeHandGestureInput(sent.subarray(184, 276))).toMatchObject({ slotAMask: 1, slotBMask: 1, pairMask: 1 });
    // B-only is the B hand re-expressed in slot A by R1 (not the pair vector with slot A zeroed)
    expect(rows[1].slice(0, 43)).toEqual(rows[2].slice(43, 86));
    expect(rows[1].slice(43).every((v) => v === 0)).toBe(true);
    backend.reply(1, 5, 14); // deterministic row → hypothesis mapping
    await flush();
    const c = rt.getSnapshot().cycle!;
    expect([c.handA.classId, c.handB?.classId, c.pair?.classId, c.batchSize]).toEqual([1, 5, 14, 3]);
    expect(c.pair?.input).toMatchObject({ handCount: 2, pairMask: 1 });
    expect(rt.getSnapshot().input?.hypotheses).toEqual(["handA", "handB", "pair"]);
    expect(rt.getSnapshot().meanInferenceMsByBatch[3]).toBeCloseTo(0.2);
  });

  it("two reported hands with one invalid → a single-hand cycle (no pair)", async () => {
    const { rt, backend } = await setup();
    const broken = clone(TWO[1]);
    broken.keypoints.wrist.imageFinite = false;
    rt.push(frame([TWO[0], broken], 1));
    await step(rt);
    expect(backend.batches).toEqual([1]);
    expect(rt.getSnapshot().input?.hypotheses).toEqual(["handA"]);
  });

  it("cadence: at most requestedHz, only on NEW frames", async () => {
    const { rt, backend, advance } = await setup();
    rt.configure(10);
    rt.push(frame([ONE], 1));
    await step(rt);
    backend.reply();
    await flush();
    advance(50);
    rt.push(frame([ONE], 2));
    await step(rt); // 50 ms < 100 ms → no attempt
    expect(backend.inputs).toHaveLength(1);
    advance(60);
    await step(rt); // new frame 2 → sent
    backend.reply();
    await flush();
    advance(200);
    await step(rt); // still frame 2 → nothing new
    expect(backend.inputs).toHaveLength(2);
    expect(() => rt.configure(0)).toThrow();
    expect(() => rt.configure(31)).toThrow();
  });

  it("latest frame wins: nothing is queued while busy; the next send uses the newest frame", async () => {
    const { rt, backend, advance } = await setup();
    rt.push(frame([ONE], 1));
    await step(rt);
    for (let i = 2; i <= 5; i++) {
      advance(100);
      rt.push(frame([shifted(ONE, 0.01 * i)], i));
      await step(rt);
    }
    expect(backend.inputs).toHaveLength(1);
    expect(rt.getSnapshot().skippedBusy).toBe(4);
    backend.reply();
    await flush();
    advance(100);
    await step(rt);
    expect(backend.inputs).toHaveLength(2);
    expect(backend.pending).toHaveLength(1);
    expect(Array.from(backend.inputs[1])).toEqual(Array.from(buildHandGestureStaticFeatures(canonicalHand2DFromRawFrame(frame([shifted(ONE, 0.05)], 5))).features));
  });

  it("stale results and results from a previous session are discarded", async () => {
    const { rt, backend, advance } = await setup();
    rt.push(frame([ONE], 1));
    await step(rt);
    advance(MAX_RESULT_AGE_MS + 1);
    backend.reply();
    await flush();
    expect(rt.getSnapshot().cycle).toBeNull();
    expect(rt.getSnapshot().staleDiscarded).toBe(1);
    rt.push(frame([ONE], 2));
    await step(rt);
    rt.push(frame([ONE], 1, "s2")); // new camera session while in flight
    backend.reply();
    await flush();
    expect(rt.getSnapshot().cycle).toBeNull();
  });

  it("tracking stale / camera stopped clear the cycle", async () => {
    const { rt, backend, advance } = await setup();
    rt.push(frame([ONE], 1));
    await step(rt);
    backend.reply();
    await flush();
    expect(rt.getSnapshot().cycle).not.toBeNull();
    advance(600);
    await step(rt);
    expect(rt.getSnapshot()).toMatchObject({ inputStatus: "trackingStale", cycle: null });
    await step(rt, false);
    expect(rt.getSnapshot().inputStatus).toBe("waitingForCamera");
  });

  it("inference errors are counted; a dead backend turns the model to error", async () => {
    const { rt, backend, advance } = await setup();
    rt.push(frame([ONE], 1));
    await step(rt);
    backend.pending.shift()!.reject(new Error("boom"));
    await flush();
    expect(rt.getSnapshot()).toMatchObject({ errors: 1, modelStatus: "ready", lastError: "Error: boom" });
    advance(100);
    rt.push(frame([ONE], 2));
    await step(rt);
    backend.alive = false;
    backend.pending.shift()!.reject(new Error("worker crashed"));
    await flush();
    expect(rt.getSnapshot()).toMatchObject({ errors: 2, modelStatus: "error" });
  });
});

// --------------------------------------------------------------------------------------------- worker protocol

class FakeWorker implements WorkerLike {
  posted: { message: Record<string, unknown>; transfer: Transferable[] }[] = [];
  terminated = false;
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: ErrorEvent) => void) | null = null;
  onmessageerror: ((e: MessageEvent) => void) | null = null;
  postMessage(message: unknown, transfer: Transferable[] = []) {
    this.posted.push({ message: message as Record<string, unknown>, transfer });
  }
  terminate() {
    this.terminated = true;
  }
  reply(data: Record<string, unknown>) {
    this.onmessage?.({ data } as MessageEvent);
  }
}

describe("OnnxHandGestureBackend protocol", () => {
  const meta = parseHandGestureMetadata(META);

  it("init sends the model URL, SHA-256, I/O names and contract sizes; run transfers the input buffer", async () => {
    const w = new FakeWorker();
    const b = new OnnxHandGestureBackend(HAND_URLS, () => w);
    const init = b.initialize(meta);
    const msg = w.posted[0].message;
    expect(msg).toMatchObject({ kind: "init", modelUrl: HAND_URLS.modelUrl, modelSha256: META.onnxSha256, inputName: "features", outputName: "logits", featureSize: 92, classCount: 17 });
    w.reply({ id: msg.id, ready: true, backend: "wasm", inputShape: ["B", "92"], outputShape: ["B", "17"] });
    expect((await init).backend).toBe("wasm");
    const input = new Float32Array(92);
    const run = b.run(input);
    const r = w.posted[1];
    expect(r.message).toMatchObject({ kind: "run", batch: 1 });
    expect(r.transfer).toEqual([input.buffer]);
    await expect(b.run(new Float32Array(92))).rejects.toThrow(/busy/);
    w.reply({ id: 999, logits: new Float32Array(17), dims: [1, 17], inferenceMs: 1 }); // wrong id: ignored
    w.reply({ id: r.message.id, logits: new Float32Array(17), dims: [1, 17], inferenceMs: 1 });
    expect((await run).dims).toEqual([1, 17]);
  });

  it("an error reply rejects only that request; a timeout terminates the worker", async () => {
    const w = new FakeWorker();
    const b = new OnnxHandGestureBackend(HAND_URLS, () => w, { initMs: 1000, runMs: 10 });
    const init = b.initialize(meta);
    w.reply({ id: w.posted[0].message.id, ready: true, backend: "wasm", inputShape: null, outputShape: null });
    await init;
    const failing = b.run(new Float32Array(92));
    w.reply({ id: w.posted[1].message.id, error: "bad input" });
    await expect(failing).rejects.toThrow("bad input");
    expect(b.alive).toBe(true);
    const slow = b.run(new Float32Array(92));
    await expect(slow).rejects.toThrow(/timed out/);
    expect(w.terminated).toBe(true);
    expect(b.alive).toBe(false);
  });

  it("initialize twice is refused (one worker / session per backend)", async () => {
    const w = new FakeWorker();
    const b = new OnnxHandGestureBackend(HAND_URLS, () => w);
    const init = b.initialize(meta);
    w.reply({ id: w.posted[0].message.id, ready: true, backend: "wasm", inputShape: null, outputShape: null });
    await init;
    await expect(b.initialize(meta)).rejects.toThrow(/already initialized/);
  });
});
