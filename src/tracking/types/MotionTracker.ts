import type { FrameContext, RawTrackingFrame } from "./RawTrackingFrame";

/** Measured (never estimated) per-model performance numbers. */
export type TrackerStageMetrics = {
  /** Inferences completed per second over the last ~1 s window. */
  fps: number;
  /** Latency of the last inference call in ms. */
  latencyMs: number;
  /** Rolling mean latency in ms. */
  meanLatencyMs: number;
};

export type TrackerMetrics = {
  body: TrackerStageMetrics;
  hands: TrackerStageMetrics;
  /** Human-readable backend description, e.g. "GPU" / "CPU". */
  backend: string;
};

/**
 * A tracking provider. Implementations own every provider-specific detail and
 * emit RawTrackingFrames. Swap the implementation to swap the tracker; the
 * rest of the application is unaffected.
 */
export interface MotionTracker {
  initialize(): Promise<void>;
  /**
   * Processes one video frame. `context.timestamp` is in ms and must strictly
   * increase between calls. Async so that worker-based or otherwise
   * asynchronous providers fit the same contract.
   */
  processFrame(source: TexImageSource, context: FrameContext): Promise<RawTrackingFrame>;
  /** Forgets all temporal state (e.g. hand tracks) at a session boundary. Models stay loaded. */
  resetSession(): void;
  getMetrics(): TrackerMetrics;
  dispose(): void;
}
