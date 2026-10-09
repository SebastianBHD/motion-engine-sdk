/**
 * Deterministic replay of a MotionObservation stream through BodyActionRuntime, wired exactly like
 * MotionCaptureApp (MotionStore subscriptions, setInterval polls), on a virtual clock. Each inference completes
 * before virtual time advances, so results depend only on the stream and the scheduling parameters.
 */
import { readFileSync } from "node:fs";
import { MotionStore } from "@/runtime/MotionStore";
import { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { BodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import type { BodyWindowRecord } from "@/perception/bodyActions/diagnostics/diagnosticEvents";
import { BodyDiagnosticRecorder } from "@/perception/bodyActions/diagnostics/BodyDiagnosticRecorder";
import type { BodyDiagnosticRecording } from "@/perception/bodyActions/diagnostics/recording";
import { HandGestureRuntime } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { HandGestureBackend } from "@/perception/handGestures/runtime/OnnxHandGestureBackend";
import type { StreamFrame } from "../fixtures/bodyStream";
import type { TrackingMode } from "@/motion/trackingMode";
import { TrackingModeStore } from "@/runtime/TrackingModeStore";
import type { ConsoleStore } from "@/ui/console/ConsoleStore";
import { attachRuntimeLogger } from "@/ui/console/runtimeLogger";

export const BODY_METADATA = JSON.parse(readFileSync("public/models/body-actions-v1/body_action_lstm_v1.metadata.json", "utf8"));
const HAND_METADATA = JSON.parse(readFileSync("public/models/hand-gestures/hand_gesture_mlp_v1.metadata.json", "utf8"));

/** Deterministic stand-in for the ONNX graph: logits are a fixed function of the exact input bytes. */
export const fakeBodyBackend = (): BodyActionBackend & { inputs: Float32Array[] } => {
  const inputs: Float32Array[] = [];
  return {
    inputs, initialize: async () => {}, dispose() {},
    run: async x => {
      inputs.push(new Float32Array(x));
      return { logits: Float32Array.from({ length: 17 }, (_, c) => { let s = 0; for (let i = c; i < x.length; i += 17) s += x[i] * ((i % 7) - 3); return s / 40; }), dims: [1, 17], latencyMs: 1 };
    },
  };
};
/** Deterministic hand stand-in; logits depend on the exact input features, every input is captured. */
const fakeHandBackend = (inputs: Float32Array[]): HandGestureBackend => ({
  alive: true, dispose() {},
  initialize: async () => ({ backend: "fake", inputShape: ["B", "92"], outputShape: ["B", "17"] }) as never,
  run: async (input, batch = 1) => {
    inputs.push(new Float32Array(input));
    const logits = new Float32Array(batch * 17);
    for (let i = 0; i < input.length; i++) logits[Math.floor(i / 92) * 17 + (i % 17)] += input[i] / 10;
    return { logits, dims: [batch, 17], inferenceMs: 0.1 };
  },
});

export type SimulationOptions = {
  pollMs?: number; pollPhaseMs?: number; hz?: number; backend?: BodyActionBackend;
  record?: string; withHands?: boolean; deliveryDelayMs?: number;
  trackingMode?: TrackingMode;
  /** TrackingMode switches at virtual times (applied to the shared store between observations, like a UI click). */
  modeChanges?: { at: number; mode: TrackingMode }[];
  /** Attach the Developer Console logger (passive) to this run. */
  logTo?: ConsoleStore;
};
export type SimulationResult = {
  runtime: BodyActionRuntime; records: BodyWindowRecord[]; recording: BodyDiagnosticRecording | null;
  rawStates: (string | null)[]; hands: HandGestureRuntime | null;
  /** Every Hand model input, in order. */
  handInputs: Float32Array[];
  /** Body backend submissions (virtual time) — proves when ONNX was (not) called. */
  bodyCalls: number[];
};

const settle = async (rt: BodyActionRuntime) => {
  for (let i = 0; i < 5; i++) await Promise.resolve();
  for (let guard = 0; rt.getSnapshot().inFlight && guard < 10_000; guard++) await new Promise(r => setTimeout(r, 0));
};

export async function simulate(stream: StreamFrame[], o: SimulationOptions = {}): Promise<SimulationResult> {
  const pollMs = o.pollMs ?? 33, phase = o.pollPhaseMs ?? 1, delay = o.deliveryDelayMs ?? 10;
  let now = 0;
  const bodyCalls: number[] = [];
  const backend = o.backend ?? fakeBodyBackend();
  const counted = { ...backend, initialize: backend.initialize.bind(backend), dispose: backend.dispose.bind(backend),
    run: (x: Float32Array) => { bodyCalls.push(now); return backend.run(x); } };
  const trackingMode = new TrackingModeStore();
  const runtime = new BodyActionRuntime(() => counted, async () => BODY_METADATA, () => now, trackingMode);
  await runtime.initialize();
  if (o.trackingMode) trackingMode.set(o.trackingMode);
  if (o.hz !== undefined) runtime.configure({}, o.hz);
  const store = new MotionStore();
  store.subscribe((_m, raw, observation) => runtime.push(observation, raw));
  let hands: HandGestureRuntime | null = null;
  const handInputs: Float32Array[] = [];
  if (o.withHands) {
    hands = new HandGestureRuntime(() => fakeHandBackend(handInputs), async () => structuredClone(HAND_METADATA), () => now);
    await hands.initialize();
    const h = hands;
    store.subscribe((_m, raw) => h.push(raw));
  }
  if (o.logTo) attachRuntimeLogger({ console: o.logTo, body: runtime, hands: hands ?? new HandGestureRuntime(() => fakeHandBackend([]), async () => structuredClone(HAND_METADATA), () => now), motion: store, trackingMode });
  const records: BodyWindowRecord[] = [];
  runtime.addDiagnosticListener(e => { if (e.kind === "window") records.push(e.record); });
  const recorder = o.record ? new BodyDiagnosticRecorder(runtime, () => now) : null;
  const rawStates: (string | null)[] = [];
  const end = stream.at(-1)!.observation.timestamp + 300;
  type Ev = { at: number; order: number; run: () => void | Promise<void> };
  const events: Ev[] = stream.map(f => ({ at: f.observation.timestamp + delay, order: 0, run: () => store.publish(f.motion, f.raw, f.observation) }));
  for (let t = phase; t <= end; t += pollMs) events.push({ at: t, order: 1, run: async () => { runtime.tick(true); await settle(runtime); rawStates.push(runtime.getSnapshot().raw ? runtime.getSnapshot().rawWindow!.key : null); } });
  if (hands) { const h = hands; for (let t = 5; t <= end; t += 33) events.push({ at: t, order: 2, run: async () => { h.tick(true); for (let i = 0; i < 5; i++) await Promise.resolve(); } }); }
  if (recorder) events.push({ at: 0, order: -1, run: () => recorder.start(o.record!, "synthetic deterministic stream (tests)") });
  for (const m of o.modeChanges ?? []) events.push({ at: m.at, order: 0.5, run: () => trackingMode.set(m.mode) });
  events.sort((a, b) => a.at - b.at || a.order - b.order);
  for (const e of events) { now = e.at; await e.run(); }
  const recording = recorder ? recorder.stop() : null;
  return { runtime, records, recording, rawStates, hands, handInputs, bodyCalls };
}
