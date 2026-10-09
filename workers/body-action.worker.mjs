/**
 * Body Actions V1 inference worker (static ES module served from the asset directory, never bundled). ONNX Runtime is
 * loaded from the sibling onnxruntime/ directory, resolved relative to THIS file, so the whole asset directory can
 * live under any base URL.
 *
 * Protocol (one request in flight; the client enforces it):
 *   → { kind: "init", modelUrl, modelHash: "sha256:…" }  ← { ready: true } | { error }
 *   → { kind: "run", input: Float32Array(30 · 64) }       ← { logits, dims: [1, 17], latencyMs } | { error }
 */
import * as ort from "../onnxruntime/ort.wasm.min.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false; // already off the UI thread
ort.env.wasm.wasmPaths = new URL("../onnxruntime/", import.meta.url).href;
let session;
let busy = false;
self.onmessage = async ({ data }) => {
  if (busy) { self.postMessage({ error: "Worker already busy" }); return; }
  busy = true;
  try {
    if (data.kind === "init") {
      const response = await fetch(data.modelUrl);
      if (!response.ok) throw new Error(`Model fetch failed: HTTP ${response.status}`);
      const bytes = await response.arrayBuffer();
      const digest = await crypto.subtle.digest("SHA-256", bytes);
      const hash = "sha256:" + Array.from(new Uint8Array(digest), x => x.toString(16).padStart(2, "0")).join("");
      if (hash !== data.modelHash) throw new Error("ONNX model hash differs from metadata");
      session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      if (session.inputNames.join() !== "input" || session.outputNames.join() !== "logits") throw new Error("ONNX graph I/O names differ");
      // Exercise the actual graph before announcing ready. This does not become a prediction.
      const probe = new ort.Tensor("float32", new Float32Array(30 * 64), [1, 30, 64]);
      const out = await session.run({ input: probe });
      const logits = out.logits;
      const valid = logits.type === "float32" && logits.dims.join() === "1,17" && logits.data.every(Number.isFinite);
      probe.dispose();
      Object.values(out).forEach(t => t.dispose());
      if (!valid) throw new Error("ONNX graph must produce finite float32 logits [1,17]");
      self.postMessage({ ready: true });
    } else if (data.kind === "run") {
      if (!session) throw new Error("Model not initialized");
      const input = new ort.Tensor("float32", data.input, [1, 30, 64]);
      const start = performance.now();
      const out = await session.run({ input });
      const latencyMs = performance.now() - start;
      const logits = out.logits;
      if (logits.type !== "float32") throw new Error("Model output is not float32");
      const values = new Float32Array(logits.data);
      const dims = [...logits.dims];
      input.dispose();
      Object.values(out).forEach(t => t.dispose());
      self.postMessage({ logits: values, dims, latencyMs }, [values.buffer]);
    } else throw new Error("Unknown worker request");
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) });
  } finally { busy = false; }
};
