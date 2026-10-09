/**
 * MotionEngine — the framework-free orchestration of the whole pipeline:
 *
 *   webcam / external <video> ─► TrackingRuntime (one step per NEW video frame)
 *     ─► MediaPipe pose + hands ─► RawTrackingFrame ─► MotionPipeline ─► MotionObservation ─► MotionStore
 *          ├─► TrackingFrameBuilder ─► public TrackingFrame          ("tracking" event / getLatestFrame())
 *          ├─► BodyActionRuntime (push + 33 ms tick) ─► BodyActionEvents ─► bodyAction* / bodyReadiness events
 *          └─► HandGestureRuntime (push + 33 ms tick) ─► HandGestureAcceptance ─► handGesture* events
 *
 * Ported from the application's orchestration (same object graph, same 33 ms polling of both runtimes, same
 * start/stop/reset order); the model runtimes are unchanged. Importing this module touches no browser global: nothing
 * runs until load() / startWebcam() / startVideo().
 */
import { CameraError, CameraManager } from "@/camera/CameraManager";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { isTrackingMode, type TrackingMode } from "@/motion/trackingMode";
import type { MotionObservation } from "@/motion/types";
import { TrackingFrameBuilder } from "@/output/TrackingFrameBuilder";
import type { TrackingFrame } from "@/output/types";
import { CONSERVATIVE_DECISION_SETTINGS, DEFAULT_DECISION_SETTINGS } from "@/perception/bodyActions/model/decision";
import { BODY_ACTIONS_V1_LABELS } from "@/perception/bodyActions/model/labels";
import { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import { loadBodyActionMetadata, OnnxBodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import { HandGestureRuntime, type HandGestureCycle } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { HandGesturePrediction } from "@/perception/handGestures/model/prediction";
import { loadHandGestureMetadata, OnnxHandGestureBackend } from "@/perception/handGestures/runtime/OnnxHandGestureBackend";
import { BODY_ACTION_V1_CAPABILITY, modelEnabledIn } from "@/runtime/capabilities";
import { createMotionTracker } from "@/runtime/composition";
import { MotionStore } from "@/runtime/MotionStore";
import { TrackingModeStore } from "@/runtime/TrackingModeStore";
import { TrackingRuntime } from "@/runtime/TrackingRuntime";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import type { MotionTracker } from "@/tracking/types/MotionTracker";
import { resolveAssetUrls, type AssetUrls } from "./assets";
import { BodyActionEvents, type BodyTransition } from "./bodyActionEvents";
import { takeEngineDeps, type CameraLike, type EngineDeps } from "./deps";
import { Emitter } from "./emitter";
import { MotionEngineError, modelError, type MotionEngineErrorCode } from "./errors";
import { HandGestureAcceptance, type HandGestureTransition } from "./handGestureAcceptance";
import type {
  AcceptancePreset, ActiveBodyAction, ActiveHandGesture, BodyReadiness, CameraDevice, ClassProbability, EngineState,
  HandGestureClassName, ModuleStatus, ModuleStatuses, MotionEngineEventName, MotionEngineEvents, MotionEngineOptions,
  SourceInfo, WebcamOptions,
} from "./types";

/** Polling period of both perception runtimes (the application's value; each runtime gates its own cadence). */
const RUNTIME_TICK_MS = 33;

type ResolvedOptions = {
  baseUrl: string | undefined;
  trackingMode: TrackingMode;
  modules: { bodyActions: boolean; handGestures: boolean };
  bodyAcceptance: AcceptancePreset;
  handAcceptance: AcceptancePreset;
  poseModel: "full" | "lite";
  gpu: boolean;
  advanced: boolean;
};

const PRESETS: readonly AcceptancePreset[] = ["responsive", "conservative"];

function resolveOptions(o: MotionEngineOptions = {}): ResolvedOptions {
  const invalid = (msg: string) => new MotionEngineError("invalid-option", msg);
  if (o.trackingMode !== undefined && !isTrackingMode(o.trackingMode)) throw invalid(`Unknown trackingMode "${String(o.trackingMode)}"`);
  for (const [key, preset] of [["bodyActions", o.bodyActions?.acceptance], ["handGestures", o.handGestures?.acceptance]] as const) {
    if (preset !== undefined && !PRESETS.includes(preset)) throw invalid(`${key}.acceptance must be "responsive" or "conservative"`);
  }
  const poseModel = o.performance?.poseModel ?? "full";
  if (poseModel !== "full" && poseModel !== "lite") throw invalid(`performance.poseModel must be "full" or "lite"`);
  if (o.assets?.baseUrl !== undefined && (typeof o.assets.baseUrl !== "string" || !o.assets.baseUrl.trim())) throw invalid("assets.baseUrl must be a non-empty string");
  return {
    baseUrl: o.assets?.baseUrl,
    trackingMode: o.trackingMode ?? "fullBody",
    modules: { bodyActions: o.modules?.bodyActions ?? true, handGestures: o.modules?.handGestures ?? true },
    bodyAcceptance: o.bodyActions?.acceptance ?? "responsive",
    handAcceptance: o.handGestures?.acceptance ?? "responsive",
    poseModel,
    gpu: o.performance?.gpu ?? true,
    advanced: o.advanced ?? false,
  };
}

const CAMERA_CODES: Record<CameraError["code"], MotionEngineErrorCode> = {
  "insecure-context": "insecure-context",
  unsupported: "camera-unsupported",
  "permission-denied": "camera-permission-denied",
  "not-found": "camera-not-found",
  busy: "camera-busy",
  unknown: "camera-failed",
};

const probabilities = (p: HandGesturePrediction): ClassProbability<HandGestureClassName>[] =>
  p.ranked.map((r) => ({ label: r.className, probability: r.probability }));

/** Creates an engine. Synchronous and side-effect free: models load on load() / startWebcam() / startVideo(). */
export function createMotionEngine(options?: MotionEngineOptions): MotionEngine {
  return new MotionEngine(options);
}

/** Video input devices. Labels are empty until camera permission has been granted once. */
export async function listCameras(): Promise<CameraDevice[]> {
  const devices = await CameraManager.listDevices();
  return devices.map((d) => ({ deviceId: d.deviceId, label: d.label, groupId: d.groupId }));
}

export class MotionEngine {
  private readonly options: ResolvedOptions;
  private readonly emitter = new Emitter<MotionEngineEvents>();
  private readonly modeStore: TrackingModeStore;
  private readonly store = new MotionStore();
  private readonly pipeline = new MotionPipeline();
  private readonly builder = new TrackingFrameBuilder();
  private readonly camera: CameraLike;
  private readonly deps: EngineDeps;
  private readonly bodyEvents = new BodyActionEvents();
  private readonly acceptance: HandGestureAcceptance;
  private readonly now = () => performance.now();

  private state: EngineState = "idle";
  private loading: Promise<void> | null = null;
  private assets: AssetUrls | null = null;
  private tracker: MotionTracker | null = null;
  private tracking: TrackingRuntime | null = null;
  private body: BodyActionRuntime | null = null;
  private hands: HandGestureRuntime | null = null;
  private modules: ModuleStatuses;
  private cleanups: (() => void)[] = [];
  private timers: ReturnType<typeof setInterval>[] = [];
  private ownedVideo: HTMLVideoElement | null = null;
  private activeVideo: HTMLVideoElement | null = null;
  private source: SourceInfo | null = null;
  private latest: TrackingFrame | null = null;
  private lastCycle: HandGestureCycle | null = null;
  private trackingErrorMessage: string | null = null;
  private startToken = 0;

  /** Prefer createMotionEngine(). */
  constructor(options?: MotionEngineOptions) {
    this.options = resolveOptions(options);
    this.deps = takeEngineDeps();
    this.camera = this.deps.camera ?? new CameraManager();
    this.modeStore = new TrackingModeStore(this.options.trackingMode);
    this.acceptance = new HandGestureAcceptance(this.options.handAcceptance);
    this.modules = {
      bodyActions: this.options.modules.bodyActions ? "loading" : "disabled",
      handGestures: this.options.modules.handGestures ? "loading" : "disabled",
    };
  }

  // ------------------------------------------------------------------------------------------------ subscriptions
  /** Subscribes to an event. Returns the unsubscribe function. */
  on<K extends MotionEngineEventName>(event: K, listener: (payload: MotionEngineEvents[K]) => void): () => void {
    return this.emitter.on(event, listener);
  }

  // ------------------------------------------------------------------------------------------------ polling
  getState(): EngineState { return this.state; }
  getModules(): ModuleStatuses { return { ...this.modules }; }
  getTrackingMode(): TrackingMode { return this.modeStore.current; }
  /** The newest TrackingFrame, or null when no source is running. */
  getLatestFrame(): TrackingFrame | null { return this.latest; }
  getActiveBodyAction(): ActiveBodyAction | null { return this.bodyEvents.getActive(); }
  getActiveHandGestures(): ActiveHandGesture[] { return this.acceptance.active(); }
  getBodyReadiness(): BodyReadiness { return this.bodyEvents.getReadiness(); }
  getSource(): SourceInfo | null { return this.source ? { ...this.source } : null; }
  /** The SDK-managed webcam stream (to render your own preview), or null. */
  get stream(): MediaStream | null { return this.camera.stream; }
  /** The <video> element currently being tracked, or null. */
  get video(): HTMLVideoElement | null { return this.activeVideo; }

  // ------------------------------------------------------------------------------------------------ lifecycle
  /** Loads MediaPipe and the enabled models. Optional: the start methods call it. Idempotent. */
  load(): Promise<void> {
    if (this.state === "disposed") return Promise.reject(new MotionEngineError("engine-disposed", "The engine has been disposed."));
    if (this.loading) return this.loading;
    this.loading = this.doLoad().catch((error) => {
      this.loading = null;
      throw error;
    });
    return this.loading;
  }

  private async doLoad(): Promise<void> {
    this.setState("loading");
    try {
      this.assets = resolveAssetUrls(this.options.baseUrl, this.deps.documentBase);
    } catch (error) {
      throw this.fail(new MotionEngineError("invalid-option", (error as Error).message, "engine", { cause: error }));
    }
    const a = this.assets;
    this.tracker = (this.deps.createTracker ?? createMotionTracker)({
      assets: { wasmPath: a.mediapipeWasm, poseModels: a.poseModel, handModel: a.handLandmarker },
      poseModel: this.options.poseModel,
      preferGpu: this.options.gpu,
    });
    this.tracking = new TrackingRuntime(this.tracker, this.pipeline, this.store, (error) => this.onTrackingError(error));
    this.cleanups.push(this.store.subscribe((raw, observation) => this.onFrame(raw, observation)));

    if (this.options.modules.bodyActions) {
      const body = new BodyActionRuntime(
        () => this.deps.createBodyBackend?.(a) ?? new OnnxBodyActionBackend({ workerUrl: a.bodyWorker, modelUrl: a.bodyModel }),
        () => this.deps.loadBodyMetadata?.(a) ?? loadBodyActionMetadata(a.bodyMetadata),
        this.now,
        this.modeStore,
      );
      body.configure(this.options.bodyAcceptance === "conservative" ? CONSERVATIVE_DECISION_SETTINGS : DEFAULT_DECISION_SETTINGS);
      body.setPredictionHistoryPaused(!this.options.advanced);
      this.body = body;
      this.cleanups.push(this.store.subscribe((raw, observation) => body.push(observation, raw)));
      this.cleanups.push(body.subscribe(() => this.onBodySnapshot()));
    }
    if (this.options.modules.handGestures) {
      const hands = new HandGestureRuntime(
        () => this.deps.createHandBackend?.(a) ?? new OnnxHandGestureBackend({ workerUrl: a.handWorker, modelUrl: a.handModel }),
        () => this.deps.loadHandMetadata?.(a) ?? loadHandGestureMetadata(a.handMetadata),
        this.now,
      );
      this.hands = hands;
      this.cleanups.push(this.store.subscribe((raw) => hands.push(raw)));
      this.cleanups.push(hands.subscribe(() => this.onHandSnapshot()));
    }
    this.cleanups.push(this.modeStore.subscribe((mode, previous) => {
      this.emitter.emit("trackingMode", { type: "trackingMode", mode, previous });
      this.refreshModules();
    }));

    // Models load in parallel with MediaPipe; a model failure only disables that module (reported via "error").
    const tracker = this.tracker;
    const models = Promise.all([this.body?.initialize(), this.hands?.initialize()]);
    const disposedMeanwhile = () => {
      // dispose() ran while loading (e.g. React StrictMode effects): release what finished initializing after it.
      tracker.dispose();
      return new MotionEngineError("engine-disposed", "The engine was disposed while loading.");
    };
    try {
      await tracker.initialize();
    } catch (error) {
      await models.catch(() => {});
      if (this.isDisposed()) throw disposedMeanwhile();
      this.teardown();
      throw this.fail(this.trackerError(error));
    }
    await models;
    if (this.isDisposed()) throw disposedMeanwhile();
    this.refreshModules();
    if (this.state === "loading") this.setState("ready");
  }

  /** Starts the SDK-managed webcam (default 1280 × 720 @ 30 fps, facingMode "user") and tracking. */
  async startWebcam(options: WebcamOptions = {}): Promise<SourceInfo> {
    this.assertUsable();
    await this.load();
    const token = this.beginStart();
    const video = options.video ?? this.ownVideo();
    try {
      const info = await this.camera.start(video, {
        deviceId: options.deviceId ?? null, facingMode: options.facingMode, width: options.width, height: options.height, frameRate: options.frameRate,
      });
      if (token !== this.startToken) throw new MotionEngineError("invalid-state", "Superseded by a newer start or stop.");
      this.source = { kind: "webcam", width: info.width, height: info.height, deviceId: info.deviceId, label: info.label, frameRate: info.frameRate };
    } catch (error) {
      this.camera.stop();
      if (token !== this.startToken) throw error;
      throw this.fail(error instanceof CameraError ? new MotionEngineError(CAMERA_CODES[error.code], error.message, "engine", { cause: error })
        : error instanceof MotionEngineError ? error : new MotionEngineError("camera-failed", String((error as Error)?.message ?? error), "engine", { cause: error }));
    }
    this.run(video);
    return this.getSource()!;
  }

  /**
   * Tracks an existing <video> (file, stream, canvas capture…). The app owns playback: frames are processed while it
   * plays. Cross-origin media must be served with CORS (crossorigin attribute), otherwise pixels are unreadable.
   */
  async startVideo(video: HTMLVideoElement): Promise<SourceInfo> {
    this.assertUsable();
    if (typeof HTMLVideoElement === "undefined" || !(video instanceof HTMLVideoElement)) {
      throw new MotionEngineError("invalid-option", "startVideo() needs an HTMLVideoElement");
    }
    await this.load();
    const token = this.beginStart();
    this.camera.stop();
    try {
      await waitForVideoMetadata(video, 10_000);
    } catch (error) {
      if (token !== this.startToken) throw error;
      throw this.fail(new MotionEngineError("video-not-ready", "The video has no decodable frames (metadata not loaded within 10 s).", "engine", { cause: error }));
    }
    if (token !== this.startToken) throw new MotionEngineError("invalid-state", "Superseded by a newer start or stop.");
    this.source = { kind: "video", width: video.videoWidth, height: video.videoHeight, deviceId: null, label: null, frameRate: null };
    this.run(video);
    return this.getSource()!;
  }

  /** Stops the source and tracking. Models stay loaded; start again at any time. Ends active actions/gestures. */
  async stop(): Promise<void> {
    if (this.state === "disposed") return;
    this.startToken++;
    const wasActive = this.state === "running" || this.state === "starting";
    this.halt("stopped");
    if (wasActive) this.setState("stopped");
  }

  /** Releases everything (camera, workers, MediaPipe). Terminal: the engine cannot be used afterwards. */
  dispose(): void {
    if (this.state === "disposed") return;
    this.startToken++;
    this.halt("stopped");
    this.teardown();
    if (this.ownedVideo) this.ownedVideo.srcObject = null;
    this.ownedVideo = null;
    this.setState("disposed");
    this.emitter.clear();
  }

  /** Switches the tracking mode without restarting the camera. */
  setTrackingMode(mode: TrackingMode): void {
    this.assertUsable();
    if (!isTrackingMode(mode)) throw new MotionEngineError("invalid-option", `Unknown trackingMode "${String(mode)}"`);
    this.modeStore.set(mode);
  }

  // ------------------------------------------------------------------------------------------------ internals
  private isDisposed(): boolean {
    return this.state === "disposed";
  }

  private assertUsable() {
    if (this.state === "disposed") throw new MotionEngineError("engine-disposed", "The engine has been disposed.");
  }

  private setState(state: EngineState) {
    if (state === this.state) return;
    const previous = this.state;
    this.state = state;
    this.emitter.emit("state", { type: "state", state, previous });
  }

  /** Engine-level failure: state "error" + "error" event. Returns the error for throwing. */
  private fail(error: MotionEngineError): MotionEngineError {
    this.setState("error");
    this.emitter.emit("error", error);
    return error;
  }

  private trackerError(error: unknown): MotionEngineError {
    const msg = String((error as Error)?.message ?? error);
    const code: MotionEngineErrorCode = /fetch|HTTP|404|Failed to load|NetworkError|Load failed|\.task|\.wasm/i.test(msg) ? "asset-load-failed" : "tracker-init-failed";
    return new MotionEngineError(code, `MediaPipe failed to initialize: ${msg}`, "engine", { cause: error });
  }

  private beginStart(): number {
    this.halt("stopped");
    this.setState("starting");
    this.trackingErrorMessage = null;
    return ++this.startToken;
  }

  private ownVideo(): HTMLVideoElement {
    if (!this.ownedVideo) {
      const v = this.deps.createVideo?.() ?? document.createElement("video");
      v.muted = true;
      v.playsInline = true;
      v.autoplay = true;
      this.ownedVideo = v;
    }
    return this.ownedVideo;
  }

  /** Same sequence as the application: tracking.start(video), then both runtimes polled every 33 ms. */
  private run(video: HTMLVideoElement) {
    this.activeVideo = video;
    this.tracking!.start(video);
    const cameraActive = () => this.store.observation !== null;
    if (this.body) {
      const body = this.body;
      this.timers.push(setInterval(() => body.tick(cameraActive()), RUNTIME_TICK_MS));
    }
    if (this.hands) {
      const hands = this.hands;
      this.timers.push(setInterval(() => hands.tick(cameraActive()), RUNTIME_TICK_MS));
    }
    this.setState("running");
  }

  /** Stops source + tracking and resets inputs, like the application's stop(). Safe to call in any state. */
  private halt(reason: "stopped") {
    for (const t of this.timers) clearInterval(t);
    this.timers = [];
    this.tracking?.stop();
    this.body?.resetInput();
    this.hands?.resetInput();
    this.camera.stop();
    this.activeVideo = null;
    this.source = null;
    this.latest = null;
    this.lastCycle = null;
    this.builder.reset();
    const now = this.now();
    this.emitBody(this.bodyEvents.reset(now, reason));
    this.emitHands(this.acceptance.reset(now, reason));
  }

  private teardown() {
    for (const c of this.cleanups.splice(0)) c();
    this.body?.dispose();
    this.hands?.dispose();
    this.tracker?.dispose();
    this.body = null;
    this.hands = null;
    this.tracker = null;
    this.tracking = null;
  }

  private onTrackingError(error: unknown) {
    const msg = String((error as Error)?.message ?? error);
    if (msg === this.trackingErrorMessage) return; // one report per distinct failure per session
    this.trackingErrorMessage = msg;
    const unusable = /SecurityError|tainted|cross-origin|CORS/i.test(msg);
    this.emitter.emit("error", new MotionEngineError(unusable ? "video-unusable" : "tracking-failed",
      unusable ? `The video pixels cannot be read (cross-origin media without CORS?): ${msg}` : `A tracking step failed: ${msg}`, "engine", { cause: error }));
  }

  private onFrame(raw: RawTrackingFrame, observation: MotionObservation) {
    const frame = this.builder.build(raw, observation);
    this.latest = frame;
    this.emitter.emit("tracking", frame);
    const present: Partial<Record<"left" | "right", number>> = {};
    for (const h of raw.hands) present[h.side] = h.track.trackId;
    this.emitHands(this.acceptance.onTracking(present, this.now()));
  }

  private refreshModules() {
    const mode = this.modeStore.current;
    const status = (model: "idle" | "loading" | "ready" | "error" | undefined, runsInMode: boolean): ModuleStatus =>
      model === "error" ? "error" : model === "ready" ? (runsInMode ? "ready" : "inactive") : "loading";
    const next: ModuleStatuses = {
      bodyActions: this.body ? status(this.body.getSnapshot().modelStatus, modelEnabledIn(BODY_ACTION_V1_CAPABILITY, mode))
        : this.options.modules.bodyActions ? this.modules.bodyActions : "disabled",
      handGestures: this.hands ? status(this.hands.getSnapshot().modelStatus, true)
        : this.options.modules.handGestures ? this.modules.handGestures : "disabled",
    };
    if (next.bodyActions !== this.modules.bodyActions || next.handGestures !== this.modules.handGestures) {
      const before = this.modules;
      this.modules = next;
      this.emitter.emit("modules", { type: "modules", modules: { ...next } });
      if (next.bodyActions === "error" && before.bodyActions !== "error") this.reportModuleError("bodyActions", before.bodyActions === "loading" ? "load" : "inference");
      if (next.handGestures === "error" && before.handGestures !== "error") this.reportModuleError("handGestures", before.handGestures === "loading" ? "load" : "inference");
    }
  }

  private reportModuleError(scope: "bodyActions" | "handGestures", phase: "load" | "inference") {
    const message = (scope === "bodyActions" ? this.body?.getSnapshot().error : this.hands?.getSnapshot().error) ?? "unknown error";
    this.emitter.emit("error", modelError(scope, message, phase));
    const now = this.now();
    if (scope === "bodyActions") this.emitBody(this.bodyEvents.reset(now, "error"));
    else this.emitHands(this.acceptance.reset(now, "error"));
  }

  private onBodySnapshot() {
    const body = this.body!;
    const s = body.getSnapshot();
    if (s.modelStatus === "ready" && s.metadata && this.modules.bodyActions === "loading"
      && (s.metadata.outputLabels.length !== BODY_ACTIONS_V1_LABELS.length || s.metadata.outputLabels.some((l, i) => l !== BODY_ACTIONS_V1_LABELS[i]))) {
      this.emitter.emit("error", new MotionEngineError("model-integrity-failed", "Body Actions metadata labels do not match Body Actions V1.", "bodyActions"));
      body.dispose();
      this.body = null;
      this.modules = { ...this.modules, bodyActions: "error" };
      this.emitter.emit("modules", { type: "modules", modules: { ...this.modules } });
      return;
    }
    this.refreshModules();
    const applies = s.modelStatus === "ready" && modelEnabledIn(BODY_ACTION_V1_CAPABILITY, this.modeStore.current);
    const { transitions, readiness, prediction } = this.bodyEvents.update(s, applies, this.now());
    this.emitBody(transitions);
    if (readiness) this.emitter.emit("bodyReadiness", { type: "bodyReadiness", ...readiness });
    if (prediction && this.options.advanced) this.emitter.emit("bodyPrediction", { type: "bodyPrediction", ...prediction });
  }

  private onHandSnapshot() {
    const s = this.hands!.getSnapshot();
    this.refreshModules();
    const cycle = s.cycle;
    if (!cycle || cycle === this.lastCycle || s.inputStatus !== "handInput") return;
    this.lastCycle = cycle;
    this.emitHands(this.acceptance.onCycle(cycle, this.now()));
    if (this.options.advanced) {
      const side = (k: "handA" | "handB") => {
        const p = cycle[k], src = cycle.sources[k];
        return p && src ? { side: src.side, value: { trackId: src.trackId, probabilities: probabilities(p) } } : null;
      };
      const a = side("handA"), b = side("handB");
      const pick = (want: "left" | "right") => (a?.side === want ? a.value : b?.side === want ? b.value : null);
      this.emitter.emit("handPrediction", {
        type: "handPrediction",
        left: pick("left"),
        right: pick("right"),
        pair: cycle.pair ? { experimental: true, probabilities: probabilities(cycle.pair) } : null,
        timings: { inferenceMs: cycle.timings.inferenceMs, totalMs: cycle.timings.totalMs },
      });
    }
  }

  private emitBody(transitions: BodyTransition[]) {
    for (const t of transitions) {
      if (t.type === "start") this.emitter.emit("bodyActionStart", { type: "bodyActionStart", ...t.action });
      else this.emitter.emit("bodyActionEnd", { type: "bodyActionEnd", ...t.action, endedAt: t.endedAt, durationMs: t.endedAt - t.action.startedAt, reason: t.reason });
    }
  }

  private emitHands(transitions: HandGestureTransition[]) {
    for (const t of transitions) {
      if (t.type === "start") this.emitter.emit("handGestureStart", { type: "handGestureStart", ...t.gesture });
      else this.emitter.emit("handGestureEnd", { type: "handGestureEnd", ...t.gesture, endedAt: t.endedAt, durationMs: t.endedAt - t.gesture.startedAt, reason: t.reason });
    }
  }
}

function waitForVideoMetadata(video: HTMLVideoElement, timeoutMs: number): Promise<void> {
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA && video.videoWidth > 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const done = (ok: boolean) => {
      clearTimeout(timer);
      video.removeEventListener("loadedmetadata", onLoaded);
      video.removeEventListener("error", onError);
      if (ok) resolve();
      else reject(new Error("video metadata unavailable"));
    };
    const onLoaded = () => done(video.videoWidth > 0);
    const onError = () => done(false);
    const timer = setTimeout(() => done(false), timeoutMs);
    video.addEventListener("loadedmetadata", onLoaded);
    video.addEventListener("error", onError);
  });
}
