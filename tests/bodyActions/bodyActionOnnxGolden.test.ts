/**
 * The REAL production Body Actions V1 graph (onnxruntime-web WASM under Node, same session options as the worker)
 * against the frozen Python ONNX Runtime CPU logits of tests/fixtures/body-actions/browser-logits.json, on the real
 * encoded [1, 30, 64] inputs of browser-input.json. The browser suite checks the same cases through the real worker.
 */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { beforeAll, describe, expect, it } from "vitest";

const MODEL = "assets/models/body-actions-v1/body_action_lstm_v1.onnx";
const META = JSON.parse(readFileSync("assets/models/body-actions-v1/body_action_lstm_v1.metadata.json", "utf8"));
const INPUT = JSON.parse(readFileSync("tests/fixtures/body-actions/browser-input.json", "utf8")) as { cases: { features: string }[] };
const EXPECTED = JSON.parse(readFileSync("tests/fixtures/body-actions/browser-logits.json", "utf8")) as {
  modelSha256: string; tolerance: number; cases: { name: string; caseIndex: number; logits: number[] }[];
};

const bytes = readFileSync(MODEL);
let session: ort.InferenceSession;
const decode = (b64: string) => { const buf = Buffer.from(b64, "base64"); return new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4); };

beforeAll(async () => {
  ort.env.wasm.numThreads = 1;
  session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
});

describe("Body Actions V1 production ONNX — golden logits", () => {
  it("model bytes, metadata and fixture agree on the model identity", () => {
    const sha = createHash("sha256").update(bytes).digest("hex");
    expect(`sha256:${sha}`).toBe(META.modelHash);
    expect(sha).toBe(EXPECTED.modelSha256);
    expect(EXPECTED.cases.length).toBeGreaterThanOrEqual(4);
  });

  for (const c of EXPECTED.cases) {
    it(`${c.name}: WASM logits match the CPU reference`, async () => {
      const input = decode(INPUT.cases[c.caseIndex].features);
      expect(input).toHaveLength(30 * 64);
      const out = await session.run({ input: new ort.Tensor("float32", new Float32Array(input), [1, 30, 64]) });
      expect(out.logits.dims).toEqual([1, 17]);
      const logits = Array.from(out.logits.data as Float32Array);
      expect(Math.max(...logits.map((v, i) => Math.abs(v - c.logits[i])))).toBeLessThanOrEqual(EXPECTED.tolerance);
    });
  }
});
