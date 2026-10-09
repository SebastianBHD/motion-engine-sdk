"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CameraManager } from "@/camera/CameraManager";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { serializeMotionFrame } from "@/motion/serialization";
import { smoothingParamsFromAmount } from "@/motion/smoothing/MotionSmoother";
import type { RetargetOptions } from "@/puppet/retargeting/MotionRetargeter";
import { DEFAULT_BODY_OPTIONS } from "@/puppet/retargeting/BodyRetargeter";
import { characterById, DEFAULT_CHARACTER_ID } from "@/puppet/characters/characters";
import { createMotionTracker } from "@/runtime/composition";
import { MotionStore, type MotionListener } from "@/runtime/MotionStore";
import { TrackingRuntime } from "@/runtime/TrackingRuntime";
import { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import { HandGestureRuntime } from "@/perception/handGestures/runtime/HandGestureRuntime";
import type { MotionTracker } from "@/tracking/types/MotionTracker";
import { RateMeter } from "@/utils/RateMeter";
import { CameraView } from "./camera/CameraView";
import { BodyDiagnosticRecorder } from "@/perception/bodyActions/diagnostics/BodyDiagnosticRecorder";
import { ConsoleStore } from "@/ui/console/ConsoleStore";
import { attachRuntimeLogger } from "@/ui/console/runtimeLogger";
import { usePolled, useStore } from "@/ui/useStoreSelector";
import { selectTrackingHealth } from "@/ui/viewModels/tracking";
import { DeveloperConsole, DEFAULT_CONSOLE_FILTERS, type ConsoleFilters } from "./console/DeveloperConsole";
import { DiagnosticsSheet } from "./diagnostics/DiagnosticsSheet";
import { AppHeader } from "./header/AppHeader";
import { LivePredictions, type DiagnosticsTarget } from "./live/LivePredictions";
import { ProbabilityPanel } from "./live/ProbabilityPanel";
import { SettingsSheet, type VisualSettings } from "./settings/SettingsSheet";
import type { PuppetHandle } from "./puppet/Mannequin";
import PuppetViewport from "./puppet/PuppetViewport";
import { TrackingModeStore } from "@/runtime/TrackingModeStore";

type Status = "idle" | "starting" | "running" | "error";

const INITIAL_SETTINGS: VisualSettings = {
  mirrored: true,
  showBody: true,
  showHands: true,
  showGrid: true,
  smoothing: 0.5,
  responsiveness: 0.5,
  rootMotion: true,
  handIk: true,
  characterId: DEFAULT_CHARACTER_ID,
};

/** Long-lived, non-React runtime objects (created once per mount). */
function createRuntime() {
  const store = new MotionStore();
  const pipeline = new MotionPipeline();
  const tracker: MotionTracker = createMotionTracker();
  let trackerReady: Promise<void> | null = null;
  // The ONE authoritative TrackingMode: puppet presentation, 3D camera framing and Body Actions capability read it.
  const trackingMode = new TrackingModeStore();
  const actions = new BodyActionRuntime(undefined, undefined, undefined, trackingMode);
  const handGestures = new HandGestureRuntime();
  const tracking = new TrackingRuntime(tracker, pipeline, store);
  return {
    store,
    trackingMode,
    actions,
    /** App-lifetime: a recording survives closing the Diagnostics sheet. Passive listener of `actions`. */
    recorder: new BodyDiagnosticRecorder(actions),
    /** Developer console events (bounded); fed by attachRuntimeLogger. */
    console: new ConsoleStore(),
    handGestures,
    pipeline,
    tracker,
    /** Loads the tracking models once; a failed load can be retried. */
    ensureTrackerReady(): Promise<void> {
      trackerReady ??= tracker.initialize().catch((err) => {
        trackerReady = null;
        throw err;
      });
      return trackerReady;
    },
    /** Stops the tracking loop and drops buffered model input (a new session must not see stale frames). */
    stopTracking() {
      tracking.stop();
      actions.resetInput();
      handGestures.resetInput();
    },
    camera: new CameraManager(),
    tracking,
    renderMeter: new RateMeter(),
  };
}

/**
 * Feeds one model runtime from the MotionStore and polls it every 33 ms; the runtime's own scheduling decides when
 * to infer. Returns the effect cleanup (unsubscribe, stop polling, dispose).
 */
function attachModelRuntime(
  store: MotionStore,
  model: { tick(cameraActive: boolean): void; initialize(): Promise<unknown>; dispose(): void },
  push: MotionListener,
): () => void {
  const unsubscribe = store.subscribe(push);
  const timer = setInterval(() => model.tick(store.observation !== null), 33);
  void model.initialize();
  return () => {
    clearInterval(timer);
    unsubscribe();
    model.dispose();
  };
}

export default function MotionCaptureApp() {
  const [runtime] = useState(createRuntime);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const puppetRef = useRef<PuppetHandle | null>(null);

  const [status, setStatus] = useState<Status>("idle");
  const [message, setMessage] = useState<string | null>(null);
  const [resolution, setResolution] = useState<{ width: number; height: number } | null>(null);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [deviceId, setDeviceId] = useState<string>("");
  const [settings, setSettings] = useState(INITIAL_SETTINGS);
  const [copyStatus, setCopyStatus] = useState<string | null>(null);
  // UI-only surface state: opening/closing any of these never touches the camera or a runtime.
  const [sidePanel, setSidePanel] = useState<"settings" | "diagnostics" | null>(null);
  const [diagnosticsTab, setDiagnosticsTab] = useState<DiagnosticsTarget>("overview");
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [consoleFilters, setConsoleFilters] = useState<ConsoleFilters>(DEFAULT_CONSOLE_FILTERS);

  const refreshDevices = useCallback(async () => {
    setDevices(await CameraManager.listDevices());
  }, []);

  const stop = useCallback(() => {
    runtime.stopTracking();
    runtime.camera.stop();
    setResolution(null);
    setStatus("idle");
    setMessage(null);
  }, [runtime]);

  const start = useCallback(
    async (requestedDevice?: string) => {
      const video = videoRef.current;
      if (!video) return;
      runtime.stopTracking();
      setStatus("starting");
      setMessage("Loading tracking models and starting camera…");
      try {
        const [info] = await Promise.all([
          runtime.camera.start(video, { deviceId: requestedDevice || null }),
          runtime.ensureTrackerReady(),
        ]);
        setResolution({ width: info.width, height: info.height });
        if (info.deviceId) setDeviceId(info.deviceId);
        runtime.tracking.start(video);
        setStatus("running");
        setMessage(null);
        void refreshDevices();
      } catch (err) {
        runtime.camera.stop();
        setStatus("error");
        setMessage(err instanceof Error ? err.message : String(err));
      }
    },
    [runtime, refreshDevices],
  );

  // ML observes unsmoothed data and schedules its own work independently of tracking.
  // Body: the runtime infers only NEW grid windows (every k-th; default all = 15 Hz). Polling never changes window content.
  useEffect(() => attachModelRuntime(runtime.store, runtime.actions, (_motion, raw, observation) => runtime.actions.push(observation, raw)), [runtime]);
  // Hand gesture MLP: observes RawTrackingFrame image landmarks; its own cadence gate decides when to infer.
  useEffect(() => attachModelRuntime(runtime.store, runtime.handGestures, (_motion, raw) => runtime.handGestures.push(raw)), [runtime]);

  // Motion-processing parameters live in the pipeline, not in React.
  useEffect(() => {
    runtime.pipeline.smoother.setSmoothing(smoothingParamsFromAmount(settings.smoothing, settings.responsiveness));
  }, [runtime, settings.smoothing, settings.responsiveness]);

  // Development aid: inspect live frames from the console (`__motionStore.motion`).
  useEffect(() => {
    if (process.env.NODE_ENV === "production") return;
    (window as unknown as { __motionStore?: MotionStore }).__motionStore = runtime.store;
    // Development/test aid: read-only access to runtime snapshots (perf + browser tests).
    (window as unknown as { __runtime?: typeof runtime }).__runtime = runtime;
  }, [runtime]);

  useEffect(() => {
    let cancelled = false;
    CameraManager.listDevices().then((list) => {
      if (!cancelled) setDevices(list);
    });
    return () => {
      cancelled = true;
      runtime.tracking.stop();
      runtime.camera.stop();
      runtime.tracker.dispose();
    };
  }, [runtime]);

  // TrackingMode picks the 3D camera framing and what the puppet imitates (and, in the Body runtime, whether
  // Body Actions V1 may run). Read from the store — never copied into React state.
  const trackingMode = useStore(runtime.trackingMode);
  const retargetOptions = useMemo<Partial<RetargetOptions>>(
    () => ({
      applyRootMotion: settings.rootMotion,
      trackingMode,
      body: { ...DEFAULT_BODY_OPTIONS, handIk: settings.handIk },
    }),
    [settings.rootMotion, trackingMode, settings.handIk],
  );
  const overlay = useMemo(
    () => ({ mirrored: settings.mirrored, showBody: settings.showBody, showHands: settings.showHands }),
    [settings.mirrored, settings.showBody, settings.showHands],
  );

  const onSettings = useCallback((patch: Partial<VisualSettings>) => setSettings((s) => ({ ...s, ...patch })), []);

  // Console logging is always attached (cheap, passive) so history exists when the console is opened.
  const runningRef = useRef(false);
  useEffect(() => { runningRef.current = status === "running"; }, [status]);
  useEffect(() => attachRuntimeLogger({
    console: runtime.console, body: runtime.actions, hands: runtime.handGestures, motion: runtime.store, trackingMode: runtime.trackingMode,
    performance: () => {
      if (!runningRef.current) return null;
      const m = runtime.tracker.getMetrics(), b = runtime.actions.getSnapshot(), h = runtime.handGestures.getSnapshot();
      return { poseFps: m.body.fps, handFps: m.hands.fps, renderFps: runtime.renderMeter.rate(performance.now()), bodyHz: b.actualHz, handHz: h.actualHz, bodyLatencyMs: b.meanLatencyMs, handLatencyMs: h.meanInferenceMs };
    },
  }), [runtime]);

  // Camera / tracking health, polled at 2 Hz (no store exists for tracker meters).
  const health = usePolled(() => selectTrackingHealth({
    running: status === "running", resolution, motion: runtime.store.motion,
    metrics: status === "running" ? runtime.tracker.getMetrics() : null,
    renderFps: runtime.renderMeter.rate(performance.now()), error: runtime.tracking.lastError,
  }), 500);

  const onReset = useCallback(() => {
    runtime.pipeline.reset();
    puppetRef.current?.reset();
  }, [runtime]);

  const onCopyFrame = useCallback(async () => {
    const frame = runtime.store.motion;
    if (!frame) {
      setCopyStatus("No MotionFrame yet");
      return;
    }
    const json = serializeMotionFrame(frame, { precision: 4, indent: 2 });
    console.log("[MotionFrame]", json);
    try {
      await navigator.clipboard.writeText(json);
      setCopyStatus("Copied (also logged to console)");
    } catch {
      setCopyStatus("Logged to console (clipboard unavailable)");
    }
    setTimeout(() => setCopyStatus(null), 2500);
  }, [runtime]);

  const openDiagnostics = useCallback((tab: DiagnosticsTarget) => { setDiagnosticsTab(tab); setSidePanel("diagnostics"); }, []);
  const togglePanel = useCallback((p: "settings" | "diagnostics") => setSidePanel(cur => (cur === p ? null : p)), []);

  const character = characterById(settings.characterId);
  const placeholder = status === "running" ? null : message ?? "Start the camera. Video never leaves this browser.";

  return (
    <main className={`app ${consoleOpen ? "with-console" : ""} ${sidePanel ? "with-side" : ""}`}>
      <AppHeader
        status={status}
        onStart={() => start(deviceId)}
        onStop={stop}
        devices={devices}
        deviceId={deviceId}
        onDevice={(id) => {
          setDeviceId(id);
          if (status === "running") void start(id);
        }}
        panels={{ settings: sidePanel === "settings", diagnostics: sidePanel === "diagnostics", console: consoleOpen }}
        onToggleSettings={() => togglePanel("settings")}
        onToggleDiagnostics={() => togglePanel("diagnostics")}
        onToggleConsole={() => setConsoleOpen((o) => !o)}
        error={status === "error" ? message : null}
      />

      <LivePredictions body={runtime.actions} hands={runtime.handGestures} trackingMode={runtime.trackingMode} health={health} onOpenDiagnostics={openDiagnostics} />

      <section className="stage">
        <figure className="stage-panel" aria-label="Webcam">
          <CameraView videoRef={videoRef} store={runtime.store} overlay={overlay} resolution={resolution} placeholder={placeholder} />
          <figcaption>
            <span>Camera · tracking overlay</span>
            <span className="legend"><span className="legend-left">■ anatomical left</span><span className="legend-right">■ anatomical right</span></span>
          </figcaption>
        </figure>
        <figure className="stage-panel" aria-label="Puppet">
          <div className="viewport" data-tracking-mode={trackingMode}>
            <PuppetViewport
              character={character}
              store={runtime.store}
              showGrid={settings.showGrid}
              trackingMode={trackingMode}
              retargetOptions={retargetOptions}
              renderMeter={runtime.renderMeter}
              handleRef={puppetRef}
            />
          </div>
          <figcaption>
            <span>Puppet · {character.name}</span>
            <span className="credit" title={character.license}>{character.credit}</span>
          </figcaption>
        </figure>
      </section>

      <ProbabilityPanel body={runtime.actions} hands={runtime.handGestures} trackingMode={runtime.trackingMode} />

      <SettingsSheet
        open={sidePanel === "settings"}
        onClose={() => setSidePanel(null)}
        settings={settings}
        onSettings={onSettings}
        trackingMode={runtime.trackingMode}
        body={runtime.actions}
        hands={runtime.handGestures}
        onResetMannequin={onReset}
      />
      <DiagnosticsSheet
        open={sidePanel === "diagnostics"}
        onClose={() => setSidePanel(null)}
        tab={diagnosticsTab}
        onTab={setDiagnosticsTab}
        store={runtime.store}
        trackingDiagnostics={runtime.tracking.diagnostics}
        trackingMode={runtime.trackingMode}
        body={runtime.actions}
        hands={runtime.handGestures}
        recorder={runtime.recorder}
        health={health}
        onCopyFrame={onCopyFrame}
        copyStatus={copyStatus}
      />
      <DeveloperConsole open={consoleOpen} onClose={() => setConsoleOpen(false)} store={runtime.console} filters={consoleFilters} onFilters={setConsoleFilters} />
    </main>
  );
}
