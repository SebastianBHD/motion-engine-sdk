import type { BodyActionMetadata } from "@/perception/bodyActions/model/metadata";
export type InferenceOutput = { logits: Float32Array; dims: number[]; latencyMs: number };
export interface BodyActionBackend {
  initialize(metadata: BodyActionMetadata): Promise<void>;
  run(input: Float32Array): Promise<InferenceOutput>;
  dispose(): void;
}
/** Where the worker script and the ONNX model are served (resolved from the engine's asset base URL). */
export type BodyActionBackendUrls = { workerUrl: string; modelUrl: string };

export async function loadBodyActionMetadata(url: string): Promise<unknown> {
  const response = await fetch(url, { signal: AbortSignal.timeout(30_000) });
  if (!response.ok) throw new Error(`Metadata fetch failed: HTTP ${response.status}`);
  return response.json();
}
/** One request in flight; terminating also rejects a pending request so nothing hangs on unmount. */
export class OnnxBodyActionBackend implements BodyActionBackend {
  private worker: Worker | null = null;
  private pending: { resolve: (value: InferenceOutput) => void; reject: (error: Error) => void; timer: ReturnType<typeof setTimeout> } | null = null;
  constructor(private readonly urls: BodyActionBackendUrls) {}
  async initialize(metadata: BodyActionMetadata): Promise<void> {
    this.worker = new Worker(this.urls.workerUrl, { type: "module" });
    this.worker.onmessage = ({ data }) => {
      const p = this.pending;
      if (!p) return;
      this.pending = null;
      clearTimeout(p.timer);
      if (data.error) p.reject(new Error(data.error));
      else p.resolve(data);
    };
    this.worker.onerror = event => this.fail(new Error(`ONNX worker failed: ${event.message}`));
    this.worker.onmessageerror = () => this.fail(new Error("ONNX worker message could not be decoded"));
    await this.request({ kind: "init", modelUrl: this.urls.modelUrl, modelHash: metadata.modelHash }, [], 30_000);
  }
  run(input: Float32Array): Promise<InferenceOutput> {
    return this.request({ kind: "run", input }, [input.buffer as ArrayBuffer], 10_000);
  }
  private request(message: unknown, transfer: Transferable[], timeout: number): Promise<InferenceOutput> {
    if (!this.worker || this.pending) return Promise.reject(new Error("ONNX worker unavailable or busy"));
    return new Promise((resolve, reject) => {
      this.pending = { resolve, reject, timer: setTimeout(() => this.fail(new Error("ONNX worker request timed out")), timeout) };
      try { this.worker!.postMessage(message, transfer); } catch (error) { this.fail(error instanceof Error ? error : new Error(String(error))); }
    });
  }
  private fail(error: Error) {
    this.worker?.terminate();
    this.worker = null;
    if (this.pending) { clearTimeout(this.pending.timer); this.pending.reject(error); this.pending = null; }
  }
  dispose() { this.fail(new Error("ONNX worker disposed")); }
}
