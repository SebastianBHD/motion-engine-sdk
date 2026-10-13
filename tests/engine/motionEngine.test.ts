/**
 * MotionEngine end to end with fakes ONLY at the edges (tracker, ONNX backends, camera, <video>, clock). Everything in
 * between is the production code: normalizer, output stage, both perception runtimes with their readiness / decision
 * logic, hand acceptance, events and lifecycle.
 */
import { readFileSync } from "node:fs";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createMotionEngine, MotionEngine } from "@/engine/MotionEngine";
import { withEngineDeps, type EngineDeps } from "@/engine/deps";
import { MotionEngineError } from "@/engine/errors";
import type { MotionEngineEventName, MotionEngineEvents, MotionEngineOptions } from "@/engine/types";
import { BODY_ACTIONS_V1_LABELS } from "@/perception/bodyActions/model/labels";
import { HAND_GESTURES_V1_LABELS } from "@/perception/handGestures/model/contract";
import type { BodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import type { HandGestureBackend } from "@/perception/handGestures/runtime/OnnxHandGestureBackend";
import type { MotionTracker } from "@/tracking/types/MotionTracker";
import type { FrameContext, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { rawFrame, rawHand } from "../fixtures/raw";

const BODY_META = JSON.parse(readFileSync("assets/models/body-actions-v1/body_action_lstm_v1.metadata.json", "utf8"));
const HAND_META = JSON.parse(readFileSync("assets/models/hand-gestures/hand_gesture_mlp_v2.1.metadata.json", "utf8"));

// ---------------------------------------------------------------------------------------------- fakes
class FakeVideoBase {}
class FakeVideo extends FakeVideoBase {
  readyState = 4; videoWidth = 1280; videoHeight = 720; srcObject: unknown = null;
  muted = false; playsInline = false; autoplay = false;
  private cbs = new Map<number, (now: number, meta: { mediaTime: number }) => void>();
  private nextId = 1;
  private mediaTime = 0;
  requestVideoFrameCallback(cb: (now: number, meta: { mediaTime: number }) => void) { const id = this.nextId++; this.cbs.set(id, cb); return id; }
  cancelVideoFrameCallback(id: number) { this.cbs.delete(id); }
  /** A new decoded frame is presented. */
  present() {
    this.mediaTime += 1 / 30;
    const cbs = [...this.cbs.values()];
    this.cbs.clear();
    for (const cb of cbs) cb(performance.now(), { mediaTime: this.mediaTime });
  }
  addEventListener() {}
  removeEventListener() {}
  pause() {}
}

type Scene = { body?: boolean; hands?: ("left" | "right")[] };
class FakeTracker implements MotionTracker {
  initialized = 0; resets = 0; disposed = 0;
  scene: Scene = { body: true, hands: [] };
  constructor(private readonly failInit = false) {}
  async initialize() { this.initialized++; if (this.failInit) throw new Error("WebGL context lost"); }
  async processFrame(_source: TexImageSource, ctx: FrameContext): Promise<RawTrackingFrame> {
    const f = rawFrame(ctx.timestamp, { frameIndex: ctx.frameIndex, sessionId: ctx.sessionId, body: this.scene.body ? undefined : null,
      hands: (this.scene.hands ?? []).map((s) => rawHand(s)) });
    return f;
  }
  resetSession() { this.resets++; }
  getMetrics() { const s = { fps: 0, latencyMs: 0, meanLatencyMs: 0 }; return { body: s, hands: s, backend: "fake" }; }
  dispose() { this.disposed++; }
}

const WAVING = BODY_ACTIONS_V1_LABELS.indexOf("hand waving");
function bodyBackend(calls: { n: number }): BodyActionBackend {
  return {
    async initialize() {},
    async run() { calls.n++; const logits = new Float32Array(17); logits[WAVING] = 10; return { logits, dims: [1, 17], latencyMs: 1 }; },
    dispose() {},
  };
}
const LIKE = HAND_GESTURES_V1_LABELS.indexOf("like");
const HEART = HAND_GESTURES_V1_LABELS.indexOf("hand_heart");
function handBackend(calls: { n: number; batches: number[] }): HandGestureBackend {
  let alive = false;
  return {
    async initialize() { alive = true; return { backend: "fake", inputShape: null, outputShape: null }; },
    async run(_input: Float32Array, batch = 1) {
      calls.n++; calls.batches.push(batch);
      const logits = new Float32Array(batch * 17);
      for (let r = 0; r < batch; r++) logits[r * 17 + (batch === 3 && r === 2 ? HEART : LIKE)] = 10; // pair row → two-hand class
      return { logits, dims: [batch, 17], inferenceMs: 1 };
    },
    get alive() { return alive; },
    dispose() { alive = false; },
  };
}

type Rig = {
  engine: MotionEngine; tracker: FakeTracker; video: FakeVideo; bodyCalls: { n: number }; handCalls: { n: number; batches: number[] };
  events: { [K in MotionEngineEventName]?: MotionEngineEvents[K][] }; camera: { starts: unknown[]; stops: number; fail: Error | null };
};
function rig(options: MotionEngineOptions = {}, overrides: Partial<EngineDeps> & { tracker?: FakeTracker } = {}): Rig {
  const tracker = overrides.tracker ?? new FakeTracker();
  const bodyCalls = { n: 0 }, handCalls = { n: 0, batches: [] as number[] };
  const video = new FakeVideo();
  const camera = { starts: [] as unknown[], stops: 0, fail: null as Error | null };
  const deps: EngineDeps = {
    createTracker: () => tracker,
    createBodyBackend: () => bodyBackend(bodyCalls),
    loadBodyMetadata: async () => structuredClone(BODY_META),
    createHandBackend: () => handBackend(handCalls),
    loadHandMetadata: async () => structuredClone(HAND_META),
    camera: {
      stream: null,
      async start(v, c) { camera.starts.push({ video: v, ...c }); if (camera.fail) throw camera.fail; return { deviceId: "cam-1", label: "Fake cam", width: 1280, height: 720, frameRate: 30 }; },
      stop() { camera.stops++; },
    },
    createVideo: () => video as unknown as HTMLVideoElement,
    documentBase: "https://app.test/",
    ...overrides,
  };
  const engine = withEngineDeps(deps, () => new MotionEngine(options));
  const events: Rig["events"] = {};
  for (const name of ["state", "error", "tracking", "modules", "trackingMode", "bodyReadiness", "bodyActionStart", "bodyActionEnd", "handGestureStart", "handGestureEnd", "bodyPrediction", "handPrediction"] as const) {
    engine.on(name, (e) => { ((events[name] ??= []) as unknown[]).push(e); });
  }
  return { engine, tracker, video, bodyCalls, handCalls, events, camera };
}
/** Advances virtual time frame by frame: runtime polling timers + one new video frame every 33 ms. */
async function play(r: Rig, ms: number, video: FakeVideo = r.video) {
  for (let t = 0; t < ms; t += 33) {
    await vi.advanceTimersByTimeAsync(33);
    video.present();
    await vi.advanceTimersByTimeAsync(0);
  }
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "performance", "Date"] });
  vi.stubGlobal("HTMLVideoElement", FakeVideoBase);
  vi.stubGlobal("HTMLMediaElement", { HAVE_METADATA: 1, HAVE_CURRENT_DATA: 2 });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

// ---------------------------------------------------------------------------------------------- tests
describe("construction", () => {
  it("is synchronous and touches no browser global (safe to import and create during SSR)", () => {
    vi.unstubAllGlobals();
    const engine = createMotionEngine();
    expect(engine.getState()).toBe("idle");
    expect(engine.getLatestFrame()).toBeNull();
    expect(engine.getModules()).toEqual({ bodyActions: "loading", handGestures: "loading" });
  });
  it("rejects invalid options with invalid-option", () => {
    const code = (o: unknown) => { try { createMotionEngine(o as MotionEngineOptions); return null; } catch (e) { return (e as MotionEngineError).code; } };
    expect(code({ trackingMode: "legs" })).toBe("invalid-option");
    expect(code({ handGestures: { acceptance: "fast" } })).toBe("invalid-option");
    expect(code({ performance: { poseModel: "heavy" } })).toBe("invalid-option");
    expect(code({ assets: { baseUrl: "" } })).toBe("invalid-option");
  });
});

describe("load()", () => {
  it("idle → loading → ready; MediaPipe and both models loaded once; idempotent", async () => {
    const r = rig();
    const a = r.engine.load(), b = r.engine.load();
    expect(a).toBe(b);
    await a;
    await r.engine.load();
    expect(r.tracker.initialized).toBe(1);
    expect(r.events.state!.map((e) => e.state)).toEqual(["loading", "ready"]);
    expect(r.engine.getModules()).toEqual({ bodyActions: "ready", handGestures: "ready" });
  });

  it("a MediaPipe failure → state error, an error event, a rejected load; load() can be retried", async () => {
    const failing = new FakeTracker(true);
    let first = true;
    const r = rig({}, { createTracker: () => (first ? (first = false, failing) : new FakeTracker()) });
    await expect(r.engine.load()).rejects.toMatchObject({ code: "tracker-init-failed", scope: "engine" });
    expect(r.engine.getState()).toBe("error");
    expect(r.events.error![0]).toBeInstanceOf(MotionEngineError);
    await r.engine.load();
    expect(r.engine.getState()).toBe("ready");
  });

  it("a model failure only disables that module: asset error event, tracking unaffected", async () => {
    const r = rig({}, { loadHandMetadata: async () => { throw new Error("Hand gesture metadata fetch failed: HTTP 404"); } });
    await r.engine.load();
    expect(r.engine.getState()).toBe("ready");
    expect(r.engine.getModules()).toEqual({ bodyActions: "ready", handGestures: "error" });
    expect(r.events.error).toEqual([expect.objectContaining({ code: "asset-load-failed", scope: "handGestures" })]);
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 200);
    expect(r.events.tracking!.length).toBeGreaterThan(3);
  });

  it("an integrity failure (model hash) is reported as model-integrity-failed", async () => {
    const r = rig({}, { createBodyBackend: () => ({ async initialize() { throw new Error("ONNX model hash differs from metadata"); }, async run() { throw new Error("x"); }, dispose() {} }) });
    await r.engine.load();
    expect(r.events.error).toEqual([expect.objectContaining({ code: "model-integrity-failed", scope: "bodyActions" })]);
  });
});

describe("modules", () => {
  it("tracking only: no model is created or called, tracking still flows", async () => {
    const created = { body: 0, hand: 0 };
    const r = rig({ modules: { bodyActions: false, handGestures: false } }, {
      createBodyBackend: () => { created.body++; return bodyBackend({ n: 0 }); },
      createHandBackend: () => { created.hand++; return handBackend({ n: 0, batches: [] }); },
    });
    r.tracker.scene = { body: true, hands: ["right"] };
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 3000);
    expect(created).toEqual({ body: 0, hand: 0 });
    expect(r.engine.getModules()).toEqual({ bodyActions: "disabled", handGestures: "disabled" });
    expect(r.events.tracking!.length).toBeGreaterThan(50);
    expect(r.events.handGestureStart ?? []).toEqual([]);
  });

  it("hands only: the body model never runs", async () => {
    const r = rig({ modules: { bodyActions: false } });
    r.tracker.scene = { body: true, hands: ["right"] };
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 3000);
    expect(r.bodyCalls.n).toBe(0);
    expect(r.handCalls.n).toBeGreaterThan(5);
  });
});

describe("sources", () => {
  it("startVideo: running; every frame becomes a public TrackingFrame; polling equals the last event", async () => {
    const r = rig();
    const info = await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    expect(info).toMatchObject({ kind: "video", width: 1280, height: 720 });
    expect(r.engine.getState()).toBe("running");
    await play(r, 330);
    const frames = r.events.tracking!;
    expect(frames.length).toBeGreaterThanOrEqual(9);
    const last = frames.at(-1)!;
    expect(r.engine.getLatestFrame()).toBe(last);
    expect(Object.keys(last).sort()).toEqual(["body", "frameIndex", "hands", "image", "sessionId", "timestamp"]);
    expect(Object.keys(last.body!.joints)).toHaveLength(19);
    expect(r.engine.video).toBe(r.video);
  });

  it("startWebcam: default constraints, an internal <video>, camera stopped on stop()", async () => {
    const r = rig();
    const info = await r.engine.startWebcam();
    expect(info).toMatchObject({ kind: "webcam", deviceId: "cam-1", label: "Fake cam", width: 1280, height: 720 });
    expect(r.camera.starts[0]).toMatchObject({ video: r.video, deviceId: null });
    await r.engine.stop();
    expect(r.camera.stops).toBeGreaterThan(0);
    expect(r.engine.getState()).toBe("stopped");
  });

  it("camera errors become SDK errors (permission denied) and the engine can start another source", async () => {
    const r = rig();
    const { CameraError } = await import("@/camera/CameraManager");
    r.camera.fail = new CameraError("denied", "permission-denied");
    await expect(r.engine.startWebcam({ facingMode: "environment" })).rejects.toMatchObject({ code: "camera-permission-denied" });
    expect(r.camera.starts[0]).toMatchObject({ facingMode: "environment" });
    expect(r.engine.getState()).toBe("error");
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    expect(r.engine.getState()).toBe("running");
  });

  it("startVideo rejects a non-video argument", async () => {
    const r = rig();
    await expect(r.engine.startVideo({} as HTMLVideoElement)).rejects.toMatchObject({ code: "invalid-option" });
  });
});

describe("tracking mode", () => {
  it("switches at runtime without restarting the camera/session; Body Actions inactive outside fullBody", async () => {
    const r = rig();
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 200);
    const session = r.engine.getLatestFrame()!.sessionId;
    const resets = r.tracker.resets;
    r.engine.setTrackingMode("upperBody");
    expect(r.engine.getTrackingMode()).toBe("upperBody");
    expect(r.engine.getModules().bodyActions).toBe("inactive");
    await play(r, 200);
    expect(r.engine.getLatestFrame()!.sessionId).toBe(session);
    expect(r.tracker.resets).toBe(resets);
    expect(r.events.trackingMode).toEqual([expect.objectContaining({ mode: "upperBody", previous: "fullBody" })]);
    r.engine.setTrackingMode("fullBody");
    expect(r.engine.getModules().bodyActions).toBe("ready");
    expect(() => r.engine.setTrackingMode("legs" as never)).toThrow(MotionEngineError);
  });
});

describe("body actions", () => {
  it("readiness → accepted action start (once) → end when the mode changes; readiness becomes notApplicable", async () => {
    const r = rig();
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 3500);
    expect(r.events.bodyReadiness!.map((e) => e.status)).toEqual(expect.arrayContaining(["acquiring", "ready"]));
    expect(r.events.bodyActionStart).toEqual([expect.objectContaining({ action: "hand waving" })]);
    expect(r.engine.getActiveBodyAction()).toMatchObject({ action: "hand waving" });
    expect(r.bodyCalls.n).toBeGreaterThan(5); // many inferences, ONE start event
    r.engine.setTrackingMode("handsOnly");
    expect(r.events.bodyActionEnd).toEqual([expect.objectContaining({ action: "hand waving", reason: "trackingModeChanged" })]);
    expect(r.engine.getActiveBodyAction()).toBeNull();
    expect(r.engine.getBodyReadiness().status).toBe("notApplicable");
  });

  it("no full body → never ready, never inferred", async () => {
    const r = rig();
    r.tracker.scene = { body: false, hands: [] };
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 3000);
    expect(r.bodyCalls.n).toBe(0);
    expect(r.engine.getBodyReadiness().status).toBe("noBody");
  });
});

describe("hand gestures", () => {
  it("anatomical right hand → start once; hand gone → end (handLost); polling agrees with events", async () => {
    const r = rig();
    r.tracker.scene = { body: true, hands: ["right"] };
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 1000);
    expect(r.events.handGestureStart).toEqual([expect.objectContaining({ hand: "right", gesture: "like", trackId: 2 })]);
    expect(r.engine.getActiveHandGestures()).toEqual([expect.objectContaining({ hand: "right", gesture: "like" })]);
    r.tracker.scene = { body: true, hands: [] };
    await play(r, 100);
    expect(r.events.handGestureEnd).toEqual([expect.objectContaining({ hand: "right", gesture: "like", reason: "handLost" })]);
    expect(r.engine.getActiveHandGestures()).toEqual([]);
  });

  it("two hands: per-hand gestures only — the pair's two-hand class is never an event; advanced exposes it as experimental", async () => {
    const r = rig({ advanced: true });
    r.tracker.scene = { body: true, hands: ["left", "right"] };
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 3500); // long enough for the Body window (2 s) + readiness, so bodyPrediction is exercised too
    expect(r.handCalls.batches).toContain(3);
    expect(r.events.handGestureStart!.map((e) => `${e.hand}:${e.gesture}`).sort()).toEqual(["left:like", "right:like"]);
    const p = r.events.handPrediction!.at(-1)!;
    expect(p.left!.probabilities[0].label).toBe("like");
    expect(p.right!.probabilities[0].label).toBe("like");
    expect(p.pair).toMatchObject({ experimental: true });
    expect(p.pair!.probabilities[0].label).toBe("hand_heart");
    expect(r.events.bodyPrediction!.length).toBeGreaterThan(0);
  });

  it("advanced output is off by default", async () => {
    const r = rig();
    r.tracker.scene = { body: true, hands: ["right"] };
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 3000);
    expect(r.events.handPrediction ?? []).toEqual([]);
    expect(r.events.bodyPrediction ?? []).toEqual([]);
  });
});

describe("stop / dispose / subscriptions", () => {
  it("stop ends active gestures (reason stopped), clears the latest frame; a restart opens a new session", async () => {
    const r = rig();
    r.tracker.scene = { body: true, hands: ["right"] };
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 1000);
    const session = r.engine.getLatestFrame()!.sessionId;
    await r.engine.stop();
    expect(r.events.handGestureEnd!.at(-1)).toMatchObject({ reason: "stopped" });
    expect(r.engine.getLatestFrame()).toBeNull();
    expect(r.engine.getActiveHandGestures()).toEqual([]);
    const n = r.events.tracking!.length;
    await play(r, 200);
    expect(r.events.tracking!.length).toBe(n); // no frames while stopped
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 200);
    expect(r.engine.getLatestFrame()!.sessionId).not.toBe(session);
  });

  it("dispose: terminal state, everything released, further calls throw engine-disposed", async () => {
    const r = rig();
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 200);
    r.engine.dispose();
    expect(r.engine.getState()).toBe("disposed");
    expect(r.events.state!.at(-1)).toMatchObject({ state: "disposed" });
    expect(r.tracker.disposed).toBe(1);
    await expect(r.engine.load()).rejects.toMatchObject({ code: "engine-disposed" });
    expect(() => r.engine.setTrackingMode("upperBody")).toThrow(MotionEngineError);
    r.engine.dispose(); // idempotent
  });

  it("unsubscribe stops delivery; a throwing listener breaks neither tracking nor other listeners", async () => {
    const r = rig();
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    let a = 0, b = 0;
    const off = r.engine.on("tracking", () => { a++; });
    r.engine.on("tracking", () => { throw new Error("consumer bug"); });
    r.engine.on("tracking", () => { b++; });
    await r.engine.startVideo(r.video as unknown as HTMLVideoElement);
    await play(r, 200);
    off();
    const before = a;
    await play(r, 200);
    expect(a).toBe(before);
    expect(b).toBeGreaterThan(before);
    expect(spy).toHaveBeenCalled();
    spy.mockRestore();
  });
});

describe("dispose during load (React StrictMode mount → unmount → mount)", () => {
  it("rejects with engine-disposed and releases the tracker that finished initializing afterwards", async () => {
    let release!: () => void;
    const tracker = new FakeTracker();
    tracker.initialize = () => new Promise<void>((r) => { tracker.initialized++; release = r; });
    const r = rig({}, { tracker });
    const loading = r.engine.load();
    r.engine.dispose();
    const disposedBefore = tracker.disposed;
    release();
    await expect(loading).rejects.toMatchObject({ code: "engine-disposed" });
    expect(tracker.disposed).toBeGreaterThan(disposedBefore); // disposed again after its late initialization
    expect(r.engine.getState()).toBe("disposed");
  });
});
