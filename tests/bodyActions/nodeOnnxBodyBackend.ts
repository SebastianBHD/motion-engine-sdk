/** The production Body V1 ONNX graph under Node (onnxruntime-web WASM, 1 thread) — same session options as the worker. */
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import type { BodyActionBackend, InferenceOutput } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";

let session: Promise<ort.InferenceSession> | null = null;
export class NodeOnnxBodyBackend implements BodyActionBackend {
  async initialize() {
    ort.env.wasm.numThreads = 1;
    session ??= ort.InferenceSession.create(readFileSync("public/models/body-actions-v1/body_action_lstm_v1.onnx"), { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    await session;
  }
  async run(input: Float32Array): Promise<InferenceOutput> {
    const s = await session!;
    const out = await s.run({ input: new ort.Tensor("float32", new Float32Array(input), [1, 30, 64]) });
    return { logits: new Float32Array(out.logits.data as Float32Array), dims: [...out.logits.dims], latencyMs: 0 };
  }
  dispose() {}
}
