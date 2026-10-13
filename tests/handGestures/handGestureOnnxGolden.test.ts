/**
 * The REAL production Hand Gestures V2.1 graph (onnxruntime-web WASM under Node, same session options as the worker)
 * against frozen logits from an independent reference (Python ONNX Runtime CPU, tests/fixtures/hand-gestures/golden-logits.json).
 * Inputs are the TS runtime's own R1 F = 92 rows (runtime-features.json). Protects actual model inference, batching
 * (the graph's dynamic batch axis is how A / B / Pair run together) and the class table.
 */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { beforeAll, describe, expect, it } from "vitest";
import { HAND_GESTURES_V1_LABELS } from "@/perception/handGestures/model/contract";

const MODEL = "assets/models/hand-gestures/hand_gesture_mlp_v2.1.onnx";
const META = JSON.parse(readFileSync("assets/models/hand-gestures/hand_gesture_mlp_v2.1.metadata.json", "utf8"));
const FEATURES = JSON.parse(readFileSync("tests/fixtures/hand-gestures/runtime-features.json", "utf8")).cases as { name: string; features: number[] }[];
const GOLDEN = JSON.parse(readFileSync("tests/fixtures/hand-gestures/golden-logits.json", "utf8")) as {
  modelSha256: string; tolerance: number; cases: { name: string; logits: number[]; top1: string }[];
};

let session: ort.InferenceSession;
const bytes = readFileSync(MODEL);
const run = async (rows: number[][]) => {
  const out = await session.run({ features: new ort.Tensor("float32", Float32Array.from(rows.flat()), [rows.length, 92]) });
  expect(out.logits.dims).toEqual([rows.length, 17]);
  return Array.from(out.logits.data as Float32Array);
};
const maxDiff = (a: number[], b: number[]) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));
const argmax = (v: number[]) => v.indexOf(Math.max(...v));

beforeAll(async () => {
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
});

describe("Hand Gestures V2 production ONNX — golden logits", () => {
  it("model bytes, metadata and fixture agree on the model identity and class table", () => {
    const sha = createHash("sha256").update(bytes).digest("hex");
    expect(sha).toBe(META.onnxSha256);
    expect(sha).toBe(GOLDEN.modelSha256);
    expect(META.classes).toEqual([...HAND_GESTURES_V1_LABELS]);
    expect(GOLDEN.cases.map((c) => c.name)).toEqual(FEATURES.map((c) => c.name));
  });

  for (const [i, c] of GOLDEN.cases.entries()) {
    it(`${c.name}: WASM logits match the CPU reference (batch 1) and the top-1 class`, async () => {
      const logits = await run([FEATURES[i].features]);
      expect(maxDiff(logits, c.logits)).toBeLessThanOrEqual(GOLDEN.tolerance);
      expect(HAND_GESTURES_V1_LABELS[argmax(logits)]).toBe(c.top1);
    });
  }

  it("one batched call (dynamic batch axis) equals the per-row calls", async () => {
    const batch = await run(FEATURES.map((c) => c.features));
    for (const [i, c] of GOLDEN.cases.entries()) {
      expect(maxDiff(batch.slice(i * 17, (i + 1) * 17), c.logits)).toBeLessThanOrEqual(GOLDEN.tolerance);
    }
  });
});
