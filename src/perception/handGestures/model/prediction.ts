/**
 * Raw (unsmoothed, unthresholded) hand-gesture prediction from model logits. No acceptance policy lives here:
 * a low-confidence top-1 stays the top-1. "No hand input" is NOT a prediction (the model is never called without a
 * valid hand); the model's background class means "a valid hand that is not one of the gestures".
 */
import { HAND_GESTURE_FEATURE_LAYOUT, HAND_GESTURE_FEATURE_SIZE } from "./hand2DFeatures";
import { HAND_GESTURES_V1_CLASS_COUNT, HAND_GESTURES_V1_LABELS, type HandGestureClassName } from "./contract";

export type RankedHandGesture = { classId: number; className: HandGestureClassName; probability: number };

/** Model-input summary derived from the F = 92 vector actually sent (masks read from the layout). */
export type HandGestureInputSummary = {
  handCount: 0 | 1 | 2;
  slotAMask: 0 | 1;
  slotBMask: 0 | 1;
  pairMask: 0 | 1;
  finite: boolean;
};

export type HandGestureTimings = {
  /** RawTrackingFrame → CanonicalHand2D → R1 → F (main thread). */
  featureMs: number;
  /** postMessage → result received (includes ONNX). */
  roundTripMs: number;
  /** session.run inside the worker. */
  inferenceMs: number;
  /** featureMs + roundTripMs. */
  totalMs: number;
};

export type HandGesturePrediction = {
  /** Capture time of the source frame (TrackingRuntime monotonic clock, ms). */
  timestampMs: number;
  frameIndex: number;
  sessionId: string;
  classId: number;
  className: HandGestureClassName;
  confidence: number;
  second: RankedHandGesture;
  /** top-1 probability − top-2 probability. */
  margin: number;
  logits: Float32Array;
  probabilities: Float32Array;
  /** All 17 classes, most probable first (ties: lower class id first). */
  ranked: RankedHandGesture[];
  input: HandGestureInputSummary;
  timings: HandGestureTimings;
};

const mask = (v: number): 0 | 1 => (v === 1 ? 1 : 0);

export function summarizeHandGestureInput(features: Float32Array): HandGestureInputSummary {
  if (features.length !== HAND_GESTURE_FEATURE_SIZE) throw new Error(`expected ${HAND_GESTURE_FEATURE_SIZE} features, got ${features.length}`);
  const L = HAND_GESTURE_FEATURE_LAYOUT;
  const slotAMask = mask(features[L.slotA.mask]);
  const slotBMask = mask(features[L.slotB.mask]);
  return {
    handCount: (slotAMask + slotBMask) as 0 | 1 | 2,
    slotAMask,
    slotBMask,
    pairMask: mask(features[L.pair.mask]),
    finite: features.every(Number.isFinite),
  };
}

/** Numerically stable softmax: exp(x − max) / Σ. Throws on empty or non-finite logits. */
export function stableSoftmax(logits: ArrayLike<number>): Float32Array {
  const n = logits.length;
  if (n === 0) throw new Error("empty logits");
  let max = -Infinity;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(logits[i])) throw new Error("non-finite logit");
    if (logits[i] > max) max = logits[i];
  }
  const exp = new Float64Array(n);
  let total = 0;
  for (let i = 0; i < n; i++) {
    exp[i] = Math.exp(logits[i] - max);
    total += exp[i];
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = exp[i] / total;
  return out;
}

export function rankHandGestures(probabilities: ArrayLike<number>): RankedHandGesture[] {
  return Array.from({ length: probabilities.length }, (_, classId) => ({
    classId,
    className: HAND_GESTURES_V1_LABELS[classId],
    probability: probabilities[classId],
  })).sort((a, b) => b.probability - a.probability || a.classId - b.classId);
}

export function buildHandGesturePrediction(args: {
  logits: Float32Array;
  dims: readonly number[];
  timestampMs: number;
  frameIndex: number;
  sessionId: string;
  input: HandGestureInputSummary;
  timings: HandGestureTimings;
}): HandGesturePrediction {
  const { logits, dims } = args;
  const K = HAND_GESTURES_V1_CLASS_COUNT;
  if (!(logits instanceof Float32Array) || logits.length !== K || dims.length !== 2 || dims[0] !== 1 || dims[1] !== K) {
    throw new Error(`invalid model output: expected float32 logits [1, ${K}]`);
  }
  const probabilities = stableSoftmax(logits);
  let sum = 0;
  for (const p of probabilities) sum += p;
  if (!probabilities.every(Number.isFinite) || Math.abs(sum - 1) > 1e-4) throw new Error("invalid probabilities");
  const ranked = rankHandGestures(probabilities);
  return {
    timestampMs: args.timestampMs,
    frameIndex: args.frameIndex,
    sessionId: args.sessionId,
    classId: ranked[0].classId,
    className: ranked[0].className,
    confidence: ranked[0].probability,
    second: ranked[1],
    margin: ranked[0].probability - ranked[1].probability,
    logits,
    probabilities,
    ranked,
    input: args.input,
    timings: args.timings,
  };
}

/** Rows of a batched output [n, 17] (row-major), validated; row i belongs to batch input row i. */
export function splitBatchLogits(logits: Float32Array, dims: readonly number[], n: number): Float32Array[] {
  const K = HAND_GESTURES_V1_CLASS_COUNT;
  if (!(logits instanceof Float32Array) || dims.length !== 2 || dims[0] !== n || dims[1] !== K || logits.length !== n * K) {
    throw new Error(`invalid model output: expected float32 logits [${n}, ${K}]`);
  }
  return Array.from({ length: n }, (_, i) => logits.slice(i * K, (i + 1) * K));
}
