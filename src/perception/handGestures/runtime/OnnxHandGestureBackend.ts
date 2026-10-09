/**
 * Client of public/hand-gesture.worker.mjs. One worker / one ONNX session for the backend's lifetime (created by
 * initialize(), never per inference); one request in flight; every request has an id and a timeout. A worker
 * crash or timeout terminates the worker and marks the backend dead (the runtime reports a model error and offers
 * a retry); an error REPLY (e.g. one failed run) rejects only that request.
 */
import type { HandGestureMetadata } from "@/perception/handGestures/model/metadata";
import { HAND_GESTURES_V1_CLASS_COUNT } from "@/perception/handGestures/model/contract";
import { HAND_GESTURE_FEATURE_SIZE } from "@/perception/handGestures/model/hand2DFeatures";

export const HAND_GESTURE_MODEL_URL = "/models/hand-gestures/hand_gesture_mlp_v1.onnx";
export const HAND_GESTURE_METADATA_URL = "/models/hand-gestures/hand_gesture_mlp_v1.metadata.json";
export const HAND_GESTURE_WORKER_URL = "/hand-gesture.worker.mjs";

export type HandGestureInferenceOutput = { logits: Float32Array; dims: number[]; inferenceMs: number };
export type HandGestureBackendInfo = { backend: string; inputShape: string[] | null; outputShape: string[] | null };

export interface HandGestureBackend {
  initialize(metadata: HandGestureMetadata): Promise<HandGestureBackendInfo>;
  /**
   * `input` = `batch` concatenated F = 92 rows (graph batch axis B); output logits [batch, 17].
   * `input` is transferred to the worker (the caller must not reuse it).
   */
  run(input: Float32Array, batch?: number): Promise<HandGestureInferenceOutput>;
  readonly alive: boolean;
  dispose(): void;
}

export async function loadHandGestureMetadata(): Promise<unknown> {
  const response = await fetch(HAND_GESTURE_METADATA_URL, { signal: AbortSignal.timeout(30_000) });
  if (!response.ok) throw new Error(`Hand gesture metadata fetch failed: HTTP ${response.status}`);
  return response.json();
}

type Pending = { id: number; resolve: (v: unknown) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> };
/** The part of `Worker` the backend uses (a real Worker satisfies it; tests pass a fake). */
export type WorkerLike = {
  postMessage(message: unknown, transfer: Transferable[]): void;
  terminate(): void;
  onmessage: ((e: MessageEvent) => void) | null;
  onerror: ((e: ErrorEvent) => void) | null;
  onmessageerror: ((e: MessageEvent) => void) | null;
};

export class OnnxHandGestureBackend implements HandGestureBackend {
  private worker: WorkerLike | null = null;
  private pending: Pending | null = null;
  private nextId = 1;

  constructor(
    private readonly createWorker: () => WorkerLike = () => new Worker(HAND_GESTURE_WORKER_URL, { type: "module" }),
    private readonly timeouts = { initMs: 30_000, runMs: 5_000 },
  ) {}

  get alive(): boolean {
    return this.worker !== null;
  }

  async initialize(metadata: HandGestureMetadata): Promise<HandGestureBackendInfo> {
    if (this.worker) throw new Error("Hand gesture backend already initialized");
    const worker = this.createWorker();
    this.worker = worker;
    worker.onmessage = ({ data }) => {
      const p = this.pending;
      if (!p || data?.id !== p.id) return; // late reply of a timed-out request: ignored
      this.pending = null;
      clearTimeout(p.timer);
      if (data.error) p.reject(new Error(data.error));
      else p.resolve(data);
    };
    worker.onerror = (event) => this.fail(new Error(`Hand gesture worker failed: ${event.message}`));
    worker.onmessageerror = () => this.fail(new Error("Hand gesture worker message could not be decoded"));
    const reply = (await this.request(
      {
        kind: "init",
        modelUrl: HAND_GESTURE_MODEL_URL,
        modelSha256: metadata.onnxSha256,
        inputName: metadata.input.name,
        outputName: metadata.output.name,
        featureSize: HAND_GESTURE_FEATURE_SIZE,
        classCount: HAND_GESTURES_V1_CLASS_COUNT,
      },
      [],
      this.timeouts.initMs,
    )) as { backend: string; inputShape: string[] | null; outputShape: string[] | null };
    return { backend: reply.backend, inputShape: reply.inputShape, outputShape: reply.outputShape };
  }

  run(input: Float32Array, batch = 1): Promise<HandGestureInferenceOutput> {
    return this.request({ kind: "run", input, batch }, [input.buffer as ArrayBuffer], this.timeouts.runMs) as Promise<HandGestureInferenceOutput>;
  }

  private request(message: Record<string, unknown>, transfer: Transferable[], timeoutMs: number): Promise<unknown> {
    if (!this.worker) return Promise.reject(new Error("Hand gesture worker unavailable"));
    if (this.pending) return Promise.reject(new Error("Hand gesture worker busy"));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending = { id, resolve, reject, timer: setTimeout(() => this.fail(new Error("Hand gesture worker request timed out")), timeoutMs) };
      try {
        this.worker!.postMessage({ ...message, id }, transfer);
      } catch (error) {
        this.fail(error instanceof Error ? error : new Error(String(error)));
      }
    });
  }

  private fail(error: Error) {
    this.worker?.terminate();
    this.worker = null;
    if (this.pending) {
      clearTimeout(this.pending.timer);
      this.pending.reject(error);
      this.pending = null;
    }
  }

  dispose() {
    this.fail(new Error("Hand gesture worker disposed"));
  }
}
