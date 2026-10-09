/**
 * The tracking loop: video frame → MotionTracker → MotionPipeline → MotionStore.
 *
 * Runs once per NEW video frame (requestVideoFrameCallback where available,
 * otherwise requestAnimationFrame + currentTime change detection). Depends only on the MotionTracker
 * interface — it does not know which provider is behind it.
 *
 * Owns step identity: every start() opens a new session (new sessionId,
 * frameIndex from 0, tracker temporal state reset); frames are numbered in
 * processing order.
 */
import type { MotionPipeline } from "@/motion/MotionPipeline";
import type { MotionTracker } from "@/tracking/types/MotionTracker";
import type { MotionStore } from "./MotionStore";
import { TrackingDiagnostics } from "./TrackingDiagnostics";

let sessionCounter = 0;
/** Unique within the page lifetime; readable in logs. */
export const newSessionId = (now = Date.now()): string => `s${now.toString(36)}-${++sessionCounter}`;

type VideoWithRVFC = HTMLVideoElement & {
  requestVideoFrameCallback?: (cb: (now: number, meta: { captureTime?: number; mediaTime: number }) => void) => number;
  cancelVideoFrameCallback?: (handle: number) => void;
};

export class TrackingRuntime {
  private video: VideoWithRVFC | null = null;
  private handle: number | null = null;
  private usingRVFC = false;
  private busy = false;
  private lastMediaTime = -1;
  private running = false;
  private sessionId: string | null = null;
  private frameIndex = 0;
  /** Last error thrown by the tracker. */
  lastError: string | null = null;
  readonly diagnostics = new TrackingDiagnostics();

  constructor(
    private readonly tracker: MotionTracker,
    private readonly pipeline: MotionPipeline,
    private readonly store: MotionStore,
    /** Called when a tracking step fails (the loop keeps running with the next frame). */
    private readonly onError: (error: unknown) => void = () => {},
  ) {}

  start(video: HTMLVideoElement): void {
    this.stop();
    this.video = video as VideoWithRVFC;
    this.running = true;
    this.sessionId = newSessionId();
    this.frameIndex = 0;
    this.tracker.resetSession();
    this.usingRVFC = typeof this.video.requestVideoFrameCallback === "function";
    this.schedule();
  }

  stop(): void {
    this.running = false;
    if (this.handle !== null && this.video) {
      if (this.usingRVFC) this.video.cancelVideoFrameCallback?.(this.handle);
      else cancelAnimationFrame(this.handle);
    }
    this.handle = null;
    this.video = null;
    this.lastMediaTime = -1;
    this.sessionId = null;
    this.tracker.resetSession();
    this.pipeline.reset();
    this.store.clear();
  }

  private schedule() {
    const video = this.video;
    if (!this.running || !video) return;
    if (this.usingRVFC) {
      this.handle = video.requestVideoFrameCallback!((now, meta) => {
        void this.step(meta.captureTime ?? now, meta.mediaTime);
      });
    } else {
      this.handle = requestAnimationFrame((now) => {
        void this.step(now, video.currentTime);
      });
    }
  }

  private async step(timestamp: number, mediaTime: number) {
    const video = this.video;
    if (!this.running || !video) return;
    const isNewFrame = mediaTime !== this.lastMediaTime;
    if (!this.busy && isNewFrame && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && video.videoWidth > 0) {
      this.busy = true;
      this.lastMediaTime = mediaTime;
      try {
        const sessionId = this.sessionId!;
        const raw = await this.tracker.processFrame(video, { timestamp, frameIndex: this.frameIndex++, sessionId });
        if (this.running && sessionId === this.sessionId) {
          const { observation } = this.pipeline.step(raw);
          this.diagnostics.record(observation);
          this.store.publish(raw, observation);
        }
        this.lastError = null;
      } catch (err) {
        this.lastError = (err as Error)?.message ?? String(err);
        this.onError(err);
      } finally {
        this.busy = false;
      }
    }
    this.schedule();
  }
}
