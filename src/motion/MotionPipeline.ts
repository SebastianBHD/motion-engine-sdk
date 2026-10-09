import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { MotionNormalizer, type NormalizerOptions } from "./normalization/MotionNormalizer";
import type { MotionObservation } from "./types";

/** One step's output: the normalized, unsmoothed observation. */
export type MotionPipelineStep = { observation: MotionObservation };

/**
 * RawTrackingFrame → MotionNormalizer → MotionObservation.
 *
 * The observation is what the Body Actions runtime and the public output stage consume. There is no smoothing here:
 * consumer-facing filtering lives in the output stage, downstream of every model input.
 */
export class MotionPipeline {
  readonly normalizer: MotionNormalizer;

  constructor(options: { normalizer?: Partial<NormalizerOptions> } = {}) {
    this.normalizer = new MotionNormalizer(options.normalizer);
  }

  step(raw: RawTrackingFrame): MotionPipelineStep {
    return { observation: this.normalizer.normalize(raw) };
  }

  reset(): void {
    this.normalizer.reset();
  }
}
