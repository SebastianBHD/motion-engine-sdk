import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { MotionNormalizer, type NormalizerOptions } from "./normalization/MotionNormalizer";
import {
  MotionSmoother,
  smoothingParamsFromAmount,
  type ContinuityParams,
  type SmoothingParams,
} from "./smoothing/MotionSmoother";
import type { MotionFrame, MotionObservation } from "./types";

/** Both outputs of one step: the raw-normalized observation and the puppet frame. */
export type MotionPipelineStep = { observation: MotionObservation; frame: MotionFrame };

/**
 * RawTrackingFrame → MotionNormalizer → MotionObservation → MotionSmoother → MotionFrame.
 *
 * `step` exposes BOTH the unsmoothed observation (future ML branch) and the
 * smoothed puppet frame. Both stages are replaceable; this class only wires them.
 */
export class MotionPipeline {
  readonly normalizer: MotionNormalizer;
  readonly smoother: MotionSmoother;

  constructor(
    options: {
      normalizer?: Partial<NormalizerOptions>;
      smoothing?: SmoothingParams;
      continuity?: Partial<ContinuityParams>;
    } = {},
  ) {
    this.normalizer = new MotionNormalizer(options.normalizer);
    this.smoother = new MotionSmoother(options.smoothing ?? smoothingParamsFromAmount(0.5), options.continuity);
  }

  step(raw: RawTrackingFrame): MotionPipelineStep {
    const observation = this.normalizer.normalize(raw);
    return { observation, frame: this.smoother.process(observation) };
  }

  /** Puppet frame only (convenience). */
  process(raw: RawTrackingFrame): MotionFrame {
    return this.step(raw).frame;
  }

  reset(): void {
    this.normalizer.reset();
    this.smoother.reset();
  }
}
