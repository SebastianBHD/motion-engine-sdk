/**
 * Holds the latest high-frequency data OUTSIDE React state, so tracking at
 * ~30 Hz and rendering at ~60 Hz never re-render the component tree.
 * Consumers read it in their own loops (render loop, overlay, debug polling).
 *
 *  - `raw`         tracker contract output (image-space keypoints, hand metadata)
 *  - `observation` normalized, UNSMOOTHED (future ML branch)
 *  - `motion`      smoothed MotionFrame (puppet branch)
 */
import type { MotionFrame, MotionObservation } from "@/motion/types";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";

export type MotionListener = (motion: MotionFrame, raw: RawTrackingFrame, observation: MotionObservation) => void;

export class MotionStore {
  motion: MotionFrame | null = null;
  observation: MotionObservation | null = null;
  raw: RawTrackingFrame | null = null;
  /** Incremented on every new frame. */
  version = 0;
  private listeners = new Set<MotionListener>();

  publish(motion: MotionFrame, raw: RawTrackingFrame, observation: MotionObservation): void {
    this.motion = motion;
    this.raw = raw;
    this.observation = observation;
    this.version++;
    for (const l of this.listeners) l(motion, raw, observation);
  }

  subscribe(listener: MotionListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  clear(): void {
    this.motion = null;
    this.raw = null;
    this.observation = null;
    this.version++;
  }
}
