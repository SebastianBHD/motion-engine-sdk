/**
 * Holds the latest high-frequency tracking data outside any framework state and fans it out to listeners
 * (the perception runtimes and the public output stage).
 *
 *  - `raw`         tracker contract output (image-space keypoints, hand metadata)
 *  - `observation` normalized, UNSMOOTHED body/hands in canonical space
 */
import type { MotionObservation } from "@/motion/types";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";

export type MotionListener = (raw: RawTrackingFrame, observation: MotionObservation) => void;

export class MotionStore {
  observation: MotionObservation | null = null;
  raw: RawTrackingFrame | null = null;
  /** Incremented on every new frame. */
  version = 0;
  private listeners = new Set<MotionListener>();

  publish(raw: RawTrackingFrame, observation: MotionObservation): void {
    this.raw = raw;
    this.observation = observation;
    this.version++;
    for (const l of this.listeners) l(raw, observation);
  }

  subscribe(listener: MotionListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  clear(): void {
    this.raw = null;
    this.observation = null;
    this.version++;
  }
}
