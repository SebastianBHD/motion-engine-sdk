/**
 * Hand Gesture MLP V1 inference worker (static ES module served from the asset directory — same pattern and the SAME
 * ONNX Runtime assets as body-action.worker.mjs, resolved relative to this file). One session per worker, created once at "init".
 *
 * Protocol (one request in flight; the client enforces it):
 *   → { kind: "init", id, modelUrl, modelSha256, inputName, outputName, featureSize, classCount }
 *   ← { id, ready: true, backend }                                  | { id, error }
 *   → { kind: "run", id, input: Float32Array(batch · featureSize), batch }   (buffer transferred; 1 ≤ batch ≤ 8)
 *   ← { id, logits: Float32Array(batch · classCount), dims: [batch, classCount], inferenceMs } | { id, error }
 * The batch axis is the graph's dynamic B: several hypotheses of one frame run in ONE session.run.
 * The input is the RAW R1 F = 92 vector: feature standardization is embedded in the graph.
 */
import * as ort from "../onnxruntime/ort.wasm.min.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false; // already off the UI thread
ort.env.wasm.wasmPaths = new URL("../onnxruntime/", import.meta.url).href;

let session = null;
let contract = null;
let busy = false;

const shapeOf = (meta) => (meta && meta.isTensor ? meta.shape.map(String) : null);

async function init(data) {
  const response = await fetch(data.modelUrl);
  if (!response.ok) throw new Error(`Model fetch failed: HTTP ${response.status}`);
  const bytes = await response.arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hash = Array.from(new Uint8Array(digest), (x) => x.toString(16).padStart(2, "0")).join("");
  if (hash !== data.modelSha256) throw new Error("ONNX model SHA-256 differs from metadata");
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
  if (session.inputNames.join() !== data.inputName || session.outputNames.join() !== data.outputName) {
    throw new Error(`ONNX graph I/O names ${session.inputNames}/${session.outputNames} differ from metadata`);
  }
  const inShape = shapeOf(session.inputMetadata?.[0]);
  const outShape = shapeOf(session.outputMetadata?.[0]);
  if (inShape && (inShape.length !== 2 || inShape[1] !== String(data.featureSize))) throw new Error(`ONNX input shape [${inShape}] ≠ [B, ${data.featureSize}]`);
  if (outShape && (outShape.length !== 2 || outShape[1] !== String(data.classCount))) throw new Error(`ONNX output shape [${outShape}] ≠ [B, ${data.classCount}]`);
  contract = data;
  // Exercise the graph once (warm-up + output check). Not a prediction.
  const probe = new ort.Tensor("float32", new Float32Array(data.featureSize), [1, data.featureSize]);
  const out = await session.run({ [data.inputName]: probe });
  const logits = out[data.outputName];
  const valid = logits.type === "float32" && logits.dims.join() === `1,${data.classCount}` && logits.data.every(Number.isFinite);
  probe.dispose();
  Object.values(out).forEach((t) => t.dispose());
  if (!valid) throw new Error(`ONNX graph must produce finite float32 logits [1, ${data.classCount}]`);
  return { ready: true, backend: "onnxruntime-web wasm (1 thread)", inputShape: inShape, outputShape: outShape };
}

const MAX_BATCH = 8;

async function run(data) {
  if (!session || !contract) throw new Error("Model not initialized");
  const batch = data.batch ?? 1;
  if (!Number.isInteger(batch) || batch < 1 || batch > MAX_BATCH) throw new Error(`batch must be 1–${MAX_BATCH}`);
  if (!(data.input instanceof Float32Array) || data.input.length !== batch * contract.featureSize) throw new Error(`input must be Float32Array(${batch} × ${contract.featureSize})`);
  const input = new ort.Tensor("float32", data.input, [batch, contract.featureSize]);
  const start = performance.now();
  const out = await session.run({ [contract.inputName]: input });
  const inferenceMs = performance.now() - start;
  const logits = out[contract.outputName];
  if (logits.type !== "float32") throw new Error("Model output is not float32");
  if (logits.dims.join() !== `${batch},${contract.classCount}`) throw new Error(`Model output dims [${logits.dims}] ≠ [${batch}, ${contract.classCount}]`);
  const values = new Float32Array(logits.data);
  const dims = [...logits.dims];
  input.dispose();
  Object.values(out).forEach((t) => t.dispose());
  return { result: { logits: values, dims, inferenceMs }, transfer: [values.buffer] };
}

self.onmessage = async ({ data }) => {
  const id = data?.id ?? null;
  if (busy) {
    self.postMessage({ id, error: "Worker already busy" });
    return;
  }
  busy = true;
  try {
    if (data.kind === "init") self.postMessage({ id, ...(await init(data)) });
    else if (data.kind === "run") {
      const { result, transfer } = await run(data);
      self.postMessage({ id, ...result }, transfer);
    } else throw new Error("Unknown worker request");
  } catch (error) {
    self.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  } finally {
    busy = false;
  }
};
