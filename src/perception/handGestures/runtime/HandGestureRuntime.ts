/**
 * Hand Gesture MLP V1 live runtime (observer only; diagnostic phase).
 *
 *   RawTrackingFrame ─► canonicalHand2DFromRawFrame ─► CanonicalHand2D hands
 *     1 valid hand  → hypothesis "handA"                      (one CanonicalHand2DFrame)
 *     2 valid hands → hypotheses "handA", "handB", "pair"     (A alone, B alone, A + B — three CanonicalHand2DFrames)
 *   each frame ─► buildHandGestureStaticFeatures (production R1, raw F = 92; never edited afterwards)
 *   ─► ONE worker call, input [n, 92] (graph batch axis), logits [n, 17] ─► stable softmax per row ─► HandGestureCycle
 *
 *  - Hand A / Hand B follow the canonical slot order of the A + B frame (A = smaller wrist image x, unmirrored).
 *  - The pair result is a HYPOTHESIS, not a final gesture. No routing policy is applied: all hypotheses are exposed.
 *  - Cadence: inference starts at most `requestedHz` times per second, only on a NEW tracking frame. One logical cycle
 *    in flight; while busy nothing is queued (counted as skippedBusy; the next tick uses the newest frame).
 *  - Zero valid hands → "noHandInput": the model is NOT called and nothing becomes the background class.
 *  - No smoothing, no thresholds: raw model output only.
 *  - Results older than MAX_RESULT_AGE_MS at arrival, or from a previous session/generation, are discarded.
 */
import { canonicalHand2DFromRawFrame } from "@/perception/adapters/runtimeHand2DAdapter";
import { canonicalHand2DFrame, type CanonicalHand2DFrame, type Hand2DInvalidReason } from "@/perception/canonical/canonicalHand2D";
import { type HandGestureMetadata, parseHandGestureMetadata } from "@/perception/handGestures/model/metadata";
import { buildHandGesturePrediction, type HandGestureInputSummary, type HandGesturePrediction, type HandGestureTimings, splitBatchLogits, summarizeHandGestureInput } from "@/perception/handGestures/model/prediction";
import { buildHandGestureStaticFeatures, HAND_GESTURE_FEATURE_SIZE } from "@/perception/handGestures/model/hand2DFeatures";
import type { Vec2 } from "@/math/types";
import type { HandSide, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import type { HandGestureBackend, HandGestureBackendInfo } from "./OnnxHandGestureBackend";

export const HAND_GESTURE_DEFAULT_HZ = 12;
export const HAND_GESTURE_HZ_RANGE = [1, 30] as const;
export const TRACKING_STALE_MS = 500;
export const MAX_RESULT_AGE_MS = 1000;
const MAX_CONSECUTIVE_ERRORS = 3;

export type HandGestureInputStatus = "waitingForCamera" | "trackingStale" | "noHandInput" | "handInput";
export type HandHypothesisKind = "handA" | "handB" | "pair";
/** Fixed batch row order of a cycle. */
export const HYPOTHESIS_ORDER: readonly HandHypothesisKind[] = ["handA", "handB", "pair"];

export type HandSlotDiagnostics = {
  /** Index of this hand in the tracker frame. */
  handIndex: number;
  joints: Vec2[];
  wrist: Vec2;
  orientation: Vec2;
  palmScale: number;
};

export type HandGestureInputDiagnostics = {
  frameIndex: number;
  sessionId: string;
  handsReported: number;
  validHands: number;
  invalidReasons: (Hand2DInvalidReason | null)[];
  /** Masks of the A + B frame (two hands) or of the single-hand frame. */
  summary: HandGestureInputSummary;
  slots: [HandSlotDiagnostics | null, HandSlotDiagnostics | null];
  eligible: boolean;
  /** Hypotheses this frame produces (1 or 3). */
  hypotheses: HandHypothesisKind[];
  featureMs: number;
};

/**
 * The tracker hand a single-hand hypothesis came from, captured at SUBMISSION (the published `input` may already
 * describe a newer frame when the result arrives). Labelling only: never part of the model input.
 */
export type HandHypothesisSource = { handIndex: number; side: HandSide; trackId: number };

/** One logical inference cycle: every hypothesis of one tracking frame, from one batched ONNX call. */
export type HandGestureCycle = {
  timestampMs: number;
  frameIndex: number;
  sessionId: string;
  handA: HandGesturePrediction;
  handB: HandGesturePrediction | null;
  pair: HandGesturePrediction | null;
  /** Anatomical source of handA / handB (pair has no single source). */
  sources: { handA: HandHypothesisSource; handB: HandHypothesisSource | null };
  batchSize: number;
  timings: HandGestureTimings;
};

export type HandGestureSnapshot = {
  modelStatus: "idle" | "loading" | "ready" | "error";
  error: string | null;
  metadata: HandGestureMetadata | null;
  backendInfo: HandGestureBackendInfo | null;
  inputStatus: HandGestureInputStatus;
  input: HandGestureInputDiagnostics | null;
  /** Latest cycle for the CURRENT hand input; null when there is no valid hand / tracking. */
  cycle: HandGestureCycle | null;
  /** Runtime clock when `cycle` arrived (for its age). */
  cycleReceivedAt: number | null;
  inFlight: boolean;
  requestedHz: number;
  actualHz: number;
  meanInferenceMs: number | null;
  /** Mean ONNX time of single-hand (batch 1) and two-hand (batch 3) cycles. */
  meanInferenceMsByBatch: Record<number, number>;
  completed: number;
  skippedBusy: number;
  noHandTicks: number;
  staleDiscarded: number;
  errors: number;
  lastError: string | null;
};

const initial = (): HandGestureSnapshot => ({
  modelStatus: "idle", error: null, metadata: null, backendInfo: null, inputStatus: "waitingForCamera", input: null,
  cycle: null, cycleReceivedAt: null, inFlight: false, requestedHz: HAND_GESTURE_DEFAULT_HZ, actualHz: 0,
  meanInferenceMs: null, meanInferenceMsByBatch: {}, completed: 0, skippedBusy: 0, noHandTicks: 0, staleDiscarded: 0, errors: 0, lastError: null,
});

type Hypothesis = { kind: HandHypothesisKind; frame: CanonicalHand2DFrame; features: Float32Array };

/**
 * Hypothesis frames of one tracker frame, all built with the production CanonicalHand2D + R1 path:
 * one valid hand → [A]; two valid hands → [A alone, B alone, A + B] with A/B = the A + B frame's slot order.
 */
export function buildHandHypotheses(frame: CanonicalHand2DFrame): { hypotheses: Hypothesis[]; reference: ReturnType<typeof buildHandGestureStaticFeatures>; referenceFrame: CanonicalHand2DFrame } | null {
  const valid = frame.hands.filter((h) => h.valid);
  if (valid.length === 0) return null;
  const referenceFrame = canonicalHand2DFrame(frame.sampleId, valid);
  const reference = buildHandGestureStaticFeatures(referenceFrame);
  const alone = (kind: HandHypothesisKind, handIndex: number): Hypothesis => {
    const f = canonicalHand2DFrame(`${frame.sampleId}/${kind}`, [referenceFrame.hands[handIndex]]);
    return { kind, frame: f, features: buildHandGestureStaticFeatures(f).features };
  };
  if (valid.length === 1) return { hypotheses: [alone("handA", 0)], reference, referenceFrame };
  const [ia, ib] = reference.slotHandIndices;
  return {
    hypotheses: [alone("handA", ia!), alone("handB", ib!), { kind: "pair", frame: referenceFrame, features: reference.features }],
    reference,
    referenceFrame,
  };
}

export class HandGestureRuntime {
  private state = initial();
  private listeners = new Set<() => void>();
  private backend: HandGestureBackend | null = null;
  private generation = 0;
  private inputGeneration = 0;
  private latest: RawTrackingFrame | null = null;
  private latestAt = -Infinity;
  private lastSentKey = "";
  private lastAttemptAt = -Infinity;
  private busy = false;
  private completions: number[] = [];
  private consecutiveErrors = 0;
  private batchStats: Record<number, { n: number; avgMs: number }> = {};

  constructor(
    private readonly backendFactory: () => HandGestureBackend,
    private readonly loadMetadata: () => Promise<unknown>,
    private readonly now: () => number = () => performance.now(),
  ) {}

  getSnapshot = (): HandGestureSnapshot => this.state;
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
  private publish(patch: Partial<HandGestureSnapshot>) {
    this.state = { ...this.state, ...patch };
    this.listeners.forEach((l) => l());
  }

  /** Loads metadata, validates it against the runtime contract, starts ONE worker/session. Idempotent while loading/ready. */
  async initialize() {
    if (this.state.modelStatus === "loading" || this.state.modelStatus === "ready") return;
    const generation = ++this.generation;
    this.publish({ modelStatus: "loading", error: null });
    let backend: HandGestureBackend | null = null;
    try {
      const metadata = parseHandGestureMetadata(await this.loadMetadata());
      if (generation !== this.generation) return;
      backend = this.backendFactory();
      this.backend = backend;
      const backendInfo = await backend.initialize(metadata);
      if (generation !== this.generation) {
        backend.dispose();
        return;
      }
      this.consecutiveErrors = 0;
      this.publish({ metadata, backendInfo, modelStatus: "ready", error: null });
    } catch (error) {
      backend?.dispose();
      if (generation === this.generation) {
        this.backend = null;
        this.publish({ modelStatus: "error", error: String(error) });
      }
    }
  }

  /** Called for every tracking step; only keeps a reference to the newest frame. */
  push(raw: RawTrackingFrame) {
    if (this.latest && this.latest.sessionId !== raw.sessionId) this.resetInput();
    this.latest = raw;
    this.latestAt = this.now();
  }

  resetInput() {
    this.inputGeneration++;
    this.latest = null;
    this.latestAt = -Infinity;
    this.lastSentKey = "";
    this.lastAttemptAt = -Infinity;
    this.completions = [];
    this.publish({ inputStatus: "waitingForCamera", input: null, cycle: null, cycleReceivedAt: null, actualHz: 0 });
  }

  configure(requestedHz: number) {
    const [lo, hi] = HAND_GESTURE_HZ_RANGE;
    if (!Number.isFinite(requestedHz) || requestedHz < lo || requestedHz > hi) throw new Error(`Inference rate must be ${lo}–${hi} Hz`);
    this.publish({ requestedHz });
  }

  private setNoInput(status: HandGestureInputStatus, input: HandGestureInputDiagnostics | null = null) {
    if (this.state.inputStatus === status && this.state.cycle === null && input === null && this.state.input === null) return;
    this.publish({ inputStatus: status, input, cycle: null, cycleReceivedAt: null });
  }

  tick(cameraActive = true): void {
    const now = this.now();
    if (!cameraActive) return this.setNoInput("waitingForCamera");
    const raw = this.latest;
    if (!raw || now - this.latestAt > TRACKING_STALE_MS) return this.setNoInput(raw ? "trackingStale" : "waitingForCamera");
    if (now - this.lastAttemptAt < 1000 / this.state.requestedHz) return;
    const key = `${raw.sessionId}#${raw.frameIndex}`;
    if (key === this.lastSentKey) return; // no new tracking frame since the last inference
    this.lastAttemptAt = now;

    const t0 = this.now();
    const frame = canonicalHand2DFromRawFrame(raw);
    const built = buildHandHypotheses(frame);
    const featureMs = this.now() - t0;
    const validHands = frame.hands.filter((h) => h.valid).length;
    const summary = built ? summarizeHandGestureInput(built.reference.features) : { handCount: 0 as const, slotAMask: 0 as const, slotBMask: 0 as const, pairMask: 0 as const, finite: true };
    const slot = (k: 0 | 1): HandSlotDiagnostics | null => {
      if (!built) return null;
      const shape = built.reference.slots[k];
      const index = built.reference.slotHandIndices[k];
      if (!shape || index === null) return null;
      const hand = built.referenceFrame.hands[index];
      return { handIndex: frame.hands.indexOf(hand), joints: hand.joints.map((p) => ({ x: p.x, y: p.y })), wrist: shape.wrist, orientation: shape.orientation, palmScale: shape.palmScale };
    };
    const hypotheses = built?.hypotheses ?? [];
    const finite = hypotheses.every((h) => h.features.every(Number.isFinite));
    const input: HandGestureInputDiagnostics = {
      frameIndex: raw.frameIndex,
      sessionId: raw.sessionId,
      handsReported: frame.hands.length,
      validHands,
      invalidReasons: frame.hands.map((h) => h.invalidReason),
      summary: { ...summary, finite },
      slots: [slot(0), slot(1)],
      eligible: hypotheses.length > 0 && finite,
      hypotheses: hypotheses.map((h) => h.kind),
      featureMs,
    };
    if (!input.eligible) {
      this.publish({ noHandTicks: this.state.noHandTicks + 1 });
      return this.setNoInput("noHandInput", input);
    }
    if (this.state.modelStatus !== "ready" || !this.backend) {
      this.publish({ inputStatus: "handInput", input });
      return;
    }
    if (this.busy) {
      this.publish({ inputStatus: "handInput", input, skippedBusy: this.state.skippedBusy + 1 });
      return;
    }
    // One batched request: rows = production R1 vectors of the hypotheses, in HYPOTHESIS_ORDER.
    const batch = new Float32Array(hypotheses.length * HAND_GESTURE_FEATURE_SIZE);
    hypotheses.forEach((h, i) => batch.set(h.features, i * HAND_GESTURE_FEATURE_SIZE));
    const summaries = hypotheses.map((h) => summarizeHandGestureInput(h.features));
    const sourceOf = (k: 0 | 1): HandHypothesisSource | null => {
      const s = input.slots[k];
      const hand = s ? raw.hands[s.handIndex] : undefined;
      return s && hand ? { handIndex: s.handIndex, side: hand.side, trackId: hand.track.trackId } : null;
    };
    const sources = { handA: sourceOf(0)!, handB: hypotheses.length > 1 ? sourceOf(1) : null };
    this.lastSentKey = key;
    this.busy = true;
    this.publish({ inputStatus: "handInput", input, inFlight: true });
    const generation = this.generation;
    const inputGeneration = this.inputGeneration;
    const backend = this.backend;
    const sentAt = this.now();
    void Promise.resolve()
      .then(() => backend.run(batch, hypotheses.length))
      .then((out) => {
        if (generation !== this.generation || inputGeneration !== this.inputGeneration) return;
        const arrived = this.now();
        if (arrived - sentAt > MAX_RESULT_AGE_MS) {
          this.publish({ staleDiscarded: this.state.staleDiscarded + 1 });
          return;
        }
        if (!Number.isFinite(out.inferenceMs) || out.inferenceMs < 0) throw new Error("invalid inference time");
        const rows = splitBatchLogits(out.logits, out.dims, hypotheses.length);
        const timings: HandGestureTimings = { featureMs, roundTripMs: arrived - sentAt, inferenceMs: out.inferenceMs, totalMs: featureMs + arrived - sentAt };
        const predictions = Object.fromEntries(hypotheses.map((h, i) => [h.kind, buildHandGesturePrediction({
          logits: rows[i], dims: [1, rows[i].length], timestampMs: raw.timestamp, frameIndex: raw.frameIndex, sessionId: raw.sessionId, input: summaries[i], timings,
        })])) as Partial<Record<HandHypothesisKind, HandGesturePrediction>>;
        const cycle: HandGestureCycle = {
          timestampMs: raw.timestamp, frameIndex: raw.frameIndex, sessionId: raw.sessionId,
          handA: predictions.handA!, handB: predictions.handB ?? null, pair: predictions.pair ?? null,
          sources, batchSize: hypotheses.length, timings,
        };
        this.consecutiveErrors = 0;
        this.completions = [...this.completions.filter((t) => arrived - t <= 2000), arrived];
        const completed = this.state.completed + 1;
        const span = this.completions.length > 1 ? (arrived - this.completions[0]) / 1000 : 0;
        const st = this.batchStats[hypotheses.length] ?? { n: 0, avgMs: 0 };
        st.avgMs = (st.avgMs * st.n + out.inferenceMs) / (st.n + 1);
        st.n++;
        this.batchStats[hypotheses.length] = st;
        this.publish({
          cycle,
          cycleReceivedAt: arrived,
          completed,
          actualHz: span > 0 ? (this.completions.length - 1) / span : 0,
          meanInferenceMs: ((this.state.meanInferenceMs ?? 0) * (completed - 1) + out.inferenceMs) / completed,
          meanInferenceMsByBatch: Object.fromEntries(Object.entries(this.batchStats).map(([k, v]) => [k, v.avgMs])),
        });
      })
      .catch((error) => {
        if (generation !== this.generation) return;
        this.consecutiveErrors++;
        const dead = !backend.alive || this.consecutiveErrors >= MAX_CONSECUTIVE_ERRORS;
        if (dead) {
          backend.dispose();
          this.backend = null;
        }
        this.publish({
          errors: this.state.errors + 1,
          lastError: String(error),
          ...(dead ? { modelStatus: "error" as const, error: String(error), cycle: null, cycleReceivedAt: null } : {}),
        });
      })
      .finally(() => {
        if (generation === this.generation) {
          this.busy = false;
          this.publish({ inFlight: false });
        }
      });
  }

  dispose() {
    this.generation++;
    this.backend?.dispose();
    this.backend = null;
    this.busy = false;
    this.resetInput();
    this.publish({ modelStatus: "idle", inFlight: false });
  }
}
