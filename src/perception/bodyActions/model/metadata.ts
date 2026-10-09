import { checkModelCompatibility, type ModelSidecar } from "../../compatibility";
import { record, type BodyActionEncoding } from "./contract";

export type BodyActionMetadata = ModelSidecar & {
  inputEncoding: BodyActionEncoding;
  outputs: { logits: { shape: ["B", 17]; dtype: "float32" } };
  classes: { index: number; name: string; ntuAction: number; ntuCode: string }[];
  modelHash: string;
};

export function parseBodyActionMetadata(value: unknown): BodyActionMetadata {
  const s = record(value);
  if (typeof s.modelId !== "string" || !s.modelId.trim() || typeof s.modelVersion !== "string" || !s.modelVersion.trim()
    || s.task !== "bodyWindow" || !Array.isArray(s.outputLabels) || !Array.isArray(s.bodyJointOrder)
    || !s.inputs || typeof s.inputs !== "object" || !s.inputEncoding
    || typeof s.modelHash !== "string" || !/^sha256:[a-f0-9]{64}$/.test(s.modelHash)) {
    throw new Error("Invalid body action metadata: required identity, contract, encoding or hash missing");
  }
  const result = checkModelCompatibility(s as BodyActionMetadata);
  if (!result.compatible) throw new Error(`Incompatible body action model: ${result.problems.join("; ")}`);
  return s as BodyActionMetadata;
}
