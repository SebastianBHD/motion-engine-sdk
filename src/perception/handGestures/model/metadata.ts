/**
 * Hand Gesture MLP V2.1 sidecar (assets/models/hand-gestures/hand_gesture_mlp_v2.1.metadata.json) → validated contract.
 * Fails closed: any mismatch with the runtime's class contract, F = 92 layout, CanonicalHand2D / R1 versions or the
 * embedded-normalization assumption throws, listing every problem.
 *
 * Normalization: the model's feature standardization is INSIDE the ONNX graph (`normalizationEmbedded: true`),
 * so the runtime feeds the raw R1 vector from buildHandGestureStaticFeatures and must NOT standardize again.
 */
import { HAND_GESTURE_FEATURE_SIZE } from "./hand2DFeatures";
import { HAND_GESTURE_2D_CONTRACT_VERSIONS } from "../../versions";
import { HAND_GESTURES_CLASSES_VERSION, HAND_GESTURES_V1_CLASS_COUNT, HAND_GESTURES_V1_LABELS } from "./contract";

export const HAND_GESTURE_MODEL_ID = "hand-gesture-mlp";

export type HandGestureMetadata = {
  model: typeof HAND_GESTURE_MODEL_ID;
  modelVersion: string;
  onnx: string;
  onnxSha256: string;
  opset: number;
  input: { name: string; dtype: "float32"; shape: ["B", number] };
  output: { name: string; dtype: "float32"; shape: ["B", number] };
  normalizationEmbedded: true;
  classes: string[];
  classesVersion: number;
  dataset: { artifact: string; datasetVersion: number; contracts: Record<string, number> };
  valMacroF1?: number;
  testMacroF1?: number;
};

const obj = (v: unknown): Record<string, unknown> => (v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {});
const sameList = (a: unknown, b: readonly unknown[]) => Array.isArray(a) && a.length === b.length && a.every((x, i) => x === b[i]);

export function handGestureMetadataProblems(value: unknown): string[] {
  const m = obj(value);
  const input = obj(m.input);
  const output = obj(m.output);
  const dataset = obj(m.dataset);
  const contracts = obj(dataset.contracts);
  const problems: string[] = [];
  const need = (ok: boolean, what: string) => {
    if (!ok) problems.push(what);
  };
  need(m.model === HAND_GESTURE_MODEL_ID, `model must be "${HAND_GESTURE_MODEL_ID}"`);
  need(typeof m.modelVersion === "string" && m.modelVersion.trim().length > 0, "modelVersion missing");
  need(typeof m.onnxSha256 === "string" && /^[a-f0-9]{64}$/.test(m.onnxSha256), "onnxSha256 must be 64 hex characters");
  need(typeof input.name === "string" && input.name.length > 0 && input.dtype === "float32", "input name / dtype float32");
  need(sameList(input.shape, ["B", HAND_GESTURE_FEATURE_SIZE]), `input shape must be ["B", ${HAND_GESTURE_FEATURE_SIZE}]`);
  need(typeof output.name === "string" && output.name.length > 0 && output.dtype === "float32", "output name / dtype float32");
  need(sameList(output.shape, ["B", HAND_GESTURES_V1_CLASS_COUNT]), `output shape must be ["B", ${HAND_GESTURES_V1_CLASS_COUNT}]`);
  need(m.normalizationEmbedded === true, "normalizationEmbedded must be true (the runtime feeds raw R1 features)");
  need(sameList(m.classes, HAND_GESTURES_V1_LABELS), "class names / order differ from src/perception/handGestures/model/contract.ts");
  need(m.classesVersion === HAND_GESTURES_CLASSES_VERSION && contracts.classesVersion === HAND_GESTURES_CLASSES_VERSION, "classes version mismatch");
  for (const [k, v] of Object.entries(HAND_GESTURE_2D_CONTRACT_VERSIONS)) need(contracts[k] === v, `dataset.contracts.${k} must be ${v}`);
  return problems;
}

export function parseHandGestureMetadata(value: unknown): HandGestureMetadata {
  const problems = handGestureMetadataProblems(value);
  if (problems.length) throw new Error(`Incompatible hand gesture model: ${problems.join("; ")}`);
  return value as HandGestureMetadata;
}
