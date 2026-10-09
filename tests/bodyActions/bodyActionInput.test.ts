import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { parseBodyActionMetadata } from "@/perception/bodyActions/model/metadata";
import { checkModelCompatibility } from "@/perception/compatibility";
import { encodeBodyActionInput } from "@/perception/bodyActions/model/features";
import { BODY_ACTION_SHAPE } from "@/perception/bodyActions/model/contract";
import { rawPrediction, softmax, topK } from "@/perception/bodyActions/model/prediction";
import type { BodyWindow } from "@/perception/windows";
import fixture from "../fixtures/body-actions/browser-input.json";
import source from "../fixtures/body-actions/ntu-parity-windows.json";
const metadataBytes = readFileSync("assets/models/body-actions-v1/body_action_lstm_v1.metadata.json");
const metadata = parseBodyActionMetadata(JSON.parse(metadataBytes.toString()));
const decode = (s: string) => new Float32Array(Uint8Array.from(Buffer.from(s, "base64")).buffer);
const tensors = (obj: { positions: string; mask: string; root: string; rootMask: string }) => Object.fromEntries((["positions", "mask", "root", "rootMask"] as const).map(key => [key, decode(obj[key])])) as BodyWindow["tensors"];

describe("body action metadata and compatibility", () => {
  it("accepts the actual encoded model through compatibility checks", () => {
    expect(checkModelCompatibility(metadata)).toEqual({ compatible: true, problems: [] });
    expect(metadata.outputLabels).toHaveLength(17);
    // class table ↔ output labels (the frozen NTU manifest is checked in research/body-actions/manifests.test.ts)
    expect(metadata.classes!.map(c => c.name)).toEqual(metadata.outputLabels);
  });
  it.each([null, {}, [], { ...metadata, inputs: null }, { ...metadata, inputEncoding: null }])("rejects malformed metadata %j", value => {
    expect(() => parseBodyActionMetadata(value)).toThrow();
  });
  it.each([
    { preprocessingVersion: 2 }, { bodyJointOrder: [...metadata.bodyJointOrder!].reverse() },
    { modelStride: 1 }, { featureCount: 63 }, { task: "handWindow" },
    { inputs: { input: { shape: ["B", 30, 63], dtype: "float32" } } },
    { inputs: { input: { shape: [0, 30, 64], dtype: "float32" } } },
    { inputs: { input: { shape: ["B", 30, 64], dtype: "int32" } } },
    { inputs: { input: { shape: null } } }, { inputs: { input: null } },
    { inputs: { ...metadata.inputs, extra: { shape: ["B"], dtype: "float32" } } },
    { outputs: { logits: { shape: ["B", 18], dtype: "float32" } } },
    { classes: metadata.classes.slice().reverse() }, { outputLabels: Array(17).fill("same") },
    { inputEncoding: { ...metadata.inputEncoding, name: "unknown" } },
    { inputEncoding: { ...metadata.inputEncoding, rawValidColumns: [3] } },
    { inputEncoding: { ...metadata.inputEncoding, standardization: { ...metadata.inputEncoding.standardization, rootStd: [0, 1, 1] } } },
    { inputEncoding: { ...metadata.inputEncoding, standardization: { ...metadata.inputEncoding.standardization, rootMean: [NaN, 1, 1] } } },
  ])("rejects incompatible fields %j", patch => {
    expect(() => parseBodyActionMetadata({ ...metadata, ...patch })).toThrow();
  });
  it("does not infer encoding from the input shape or bypass legacy four-input validation", () => {
    const legacy = { ...metadata, inputEncoding: undefined };
    expect(checkModelCompatibility(legacy).compatible).toBe(false);
  });
});

describe("Python ↔ TypeScript standardized input", () => {
  it("pins production statistics and expected shape", () => {
    expect(createHash("sha256").update(metadataBytes).digest("hex")).toBe(fixture.metadataSha256);
    expect(fixture.shape).toEqual(BODY_ACTION_SHAPE);
  });
  for (const c of fixture.cases) it(`matches every float32 BIT (including signed zero): ${c.name}`, () => {
    const t = tensors(c.tensors ?? source.cases[c.sourceCase!].expected);
    const actual = encodeBodyActionInput(t, metadata.inputEncoding.standardization);
    expect(actual.length).toBe(1920);
    expect(Buffer.from(actual.buffer).toString("base64")).toBe(c.features);
    for (let frame = 0; frame < 30; frame++) for (let j = 0; j < 16; j++) {
      const valid = j < 15 ? t.mask[frame * 15 + j] : t.rootMask[frame];
      expect(actual[frame * 64 + j * 4 + 3]).toBe(valid);
      if (!valid) for (let axis = 0; axis < 3; axis++) expect(Math.abs(actual[frame * 64 + j * 4 + axis])).toBe(0);
    }
  });
  it("encodes per-joint xy zv then root; catches non-finite input and fractional masks", () => {
    const t = tensors(source.cases[0].expected);
    const stats = { jointMean: Array.from({ length: 15 }, () => [0, 0, 0]), jointStd: Array.from({ length: 15 }, () => [1, 1, 1]), rootMean: [0, 0, 0], rootStd: [1, 1, 1] };
    t.mask.fill(1); t.rootMask.fill(1);
    t.positions.forEach((_, i) => t.positions[i] = i + 1);
    t.root.forEach((_, i) => t.root[i] = 2000 + i);
    const out = encodeBodyActionInput(t, stats);
    expect([...out.slice(0, 8)]).toEqual([1, 2, 3, 1, 4, 5, 6, 1]);
    expect([...out.slice(60, 68)]).toEqual([2000, 2001, 2002, 1, 46, 47, 48, 1]);
    t.mask[0] = 0.5;
    expect(() => encodeBodyActionInput(t, stats)).toThrow(/binary/);
    t.mask[0] = 0; t.positions[0] = Infinity;
    expect(() => encodeBodyActionInput(t, stats)).toThrow(/non-finite/);
    expect(() => encodeBodyActionInput({ ...t, positions: new Float32Array(1) }, stats)).toThrow();
  });
});

describe("probabilities and output validation", () => {
  it("stable softmax at huge magnitudes, shift invariance and normalization", () => {
    const a = softmax([10000, 10001, -10000]);
    expect(a.reduce((x, y) => x + y)).toBeCloseTo(1, 15);
    expect(a).toEqual(softmax([0, 1, -20000]));
    expect(softmax(Array(17).fill(0))).toEqual(Array(17).fill(1 / 17));
  });
  it("top K has stable tie order", () => expect(topK([0.2, 0.6, 0.2], ["a", "b", "c"], 2).map(x => x.index)).toEqual([1, 0]));
  it.each([{ x: [] }, { x: [NaN] }, { x: [Infinity] }, { x: [-Infinity] }])("rejects non-finite or empty logits %j", ({ x }) => expect(() => softmax(x)).toThrow());
  it("rejects malformed output dimensions, dtype and non-finite outputs", () => {
    for (const [data, dims] of [[new Float32Array(16), [1, 17]], [new Float32Array(17), [17]], [new Float64Array(17), [1, 17]], [new Float32Array(17).fill(NaN), [1, 17]]] as const) {
      expect(() => rawPrediction(data, dims, metadata.outputLabels, 0)).toThrow();
    }
  });
});
