/**
 * The single authoritative TrackingMode of one engine. Everything that depends on the mode (Body Actions
 * capability/readiness, module status, the public trackingMode event) reads it from here, so nothing keeps its own
 * copy. Changing it never touches the camera or MediaPipe.
 */
import { DEFAULT_TRACKING_MODE, isTrackingMode, type TrackingMode } from "@/motion/trackingMode";

export class TrackingModeStore {
  private mode: TrackingMode;
  private listeners = new Set<(mode: TrackingMode, previous: TrackingMode) => void>();
  constructor(initial: TrackingMode = DEFAULT_TRACKING_MODE) { this.mode = initial; }
  get current(): TrackingMode { return this.mode; }
  getSnapshot = (): TrackingMode => this.mode;
  subscribe = (listener: (mode: TrackingMode, previous: TrackingMode) => void): (() => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };
  set(mode: TrackingMode): void {
    if (!isTrackingMode(mode)) throw new Error(`Unknown tracking mode: ${String(mode)}`);
    if (mode === this.mode) return;
    const previous = this.mode;
    this.mode = mode;
    for (const l of this.listeners) l(mode, previous);
  }
}
