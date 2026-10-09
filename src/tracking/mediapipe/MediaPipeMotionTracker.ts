import type { MotionTracker, TrackerMetrics } from "@/tracking/types/MotionTracker";
import type { FrameContext, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { captureFrame } from "@/tracking/frameCapture";
import { HandSideTracker } from "@/tracking/HandSideTracker";
import { RateMeter } from "@/utils/RateMeter";
import { adaptMediaPipeResults, type MPHandResult, type MPPoseResult } from "./MediaPipeAdapter";
import { MediaPipeHandTracker } from "./MediaPipeHandTracker";
import { MediaPipePoseTracker } from "./MediaPipePoseTracker";
import { DEFAULT_MEDIAPIPE_OPTIONS, type MediaPipeTrackerOptions } from "./config";

/** Minimal detector surface (lets tests inject fakes; production uses the MediaPipe wrappers). */
export type Detector<R> = {
  initialize(): Promise<void>;
  detect(source: TexImageSource, timestamp: number): R | null;
  dispose(): void;
  delegate: string;
};

/**
 * MotionTracker implementation backed by MediaPipe Tasks Vision
 * (PoseLandmarker + HandLandmarker). Everything MediaPipe-specific is contained
 * in this folder; the output is a provider-neutral RawTrackingFrame.
 */
export class MediaPipeMotionTracker implements MotionTracker {
  private readonly pose: Detector<MPPoseResult>;
  private readonly hands: Detector<MPHandResult>;
  private readonly sides = new HandSideTracker();
  private readonly poseMeter = new RateMeter();
  private readonly handMeter = new RateMeter();
  private readonly shareFrame: boolean;
  private lastTimestamp = -1;

  constructor(
    options: Partial<MediaPipeTrackerOptions> & Pick<MediaPipeTrackerOptions, "assets">,
    detectors?: { pose: Detector<MPPoseResult>; hands: Detector<MPHandResult> },
  ) {
    const opts = { ...DEFAULT_MEDIAPIPE_OPTIONS, ...options };
    const { wasmPath, poseModels, handModel } = opts.assets;
    this.pose = detectors?.pose ?? new MediaPipePoseTracker(wasmPath, poseModels[opts.poseModel], opts.poseModel, opts.preferGpu);
    this.hands = detectors?.hands ?? new MediaPipeHandTracker(wasmPath, handModel, opts.preferGpu);
    this.shareFrame = opts.shareFrame;
  }

  async initialize(): Promise<void> {
    // Sequential: both landmarkers share one WASM fileset/runtime load.
    await this.pose.initialize();
    await this.hands.initialize();
  }

  async processFrame(source: TexImageSource, context: FrameContext): Promise<RawTrackingFrame> {
    // MediaPipe VIDEO mode requires strictly increasing integer-ish timestamps.
    const ts = Math.max(Math.round(context.timestamp), this.lastTimestamp + 1);
    this.lastTimestamp = ts;

    // One immutable image for BOTH models (see tracking/frameCapture.ts).
    const tStart = performance.now();
    const frame = captureFrame(source, context.timestamp, this.shareFrame);
    try {
      const t0 = performance.now();
      const poseResult = this.pose.detect(frame.image, ts);
      const t1 = performance.now();
      const handResult = this.hands.detect(frame.image, ts);
      const t2 = performance.now();

      this.poseMeter.tick(t1, t1 - t0);
      this.handMeter.tick(t2, t2 - t1);

      return adaptMediaPipeResults(
        context,
        { width: frame.width, height: frame.height },
        poseResult,
        handResult,
        this.sides,
        { captureMs: frame.captureMs, poseMs: t1 - t0, handMs: t2 - t1, totalMs: t2 - tStart, sharedImage: frame.shared, sideLogicVersion: this.sides.logicVersion },
      );
    } finally {
      frame.release();
    }
  }

  resetSession(): void {
    // Hand tracks never cross a session boundary. MediaPipe timestamps stay
    // monotonic (the landmarkers keep their own internal video state).
    this.sides.reset();
  }

  getMetrics(): TrackerMetrics {
    const now = performance.now();
    return {
      body: {
        fps: this.poseMeter.rate(now),
        latencyMs: this.poseMeter.lastDurationMs,
        meanLatencyMs: this.poseMeter.meanDurationMs,
      },
      hands: {
        fps: this.handMeter.rate(now),
        latencyMs: this.handMeter.lastDurationMs,
        meanLatencyMs: this.handMeter.meanDurationMs,
      },
      backend: `pose ${this.pose.delegate} · hands ${this.hands.delegate}`,
    };
  }

  dispose(): void {
    this.pose.dispose();
    this.hands.dispose();
    this.poseMeter.reset();
    this.handMeter.reset();
    this.sides.reset();
  }
}
