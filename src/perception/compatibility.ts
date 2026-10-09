/**
 * Versioned model-input contracts. Legacy sidecars consume preprocessing tensors;
 * an explicit encoding discriminator selects an additional validated encoder.
 */
import { CANONICAL_BODY_JOINTS } from "./canonical/canonicalBodySpec";
import { CANONICAL_HAND_JOINTS } from "./canonical/canonicalHandSpec";
import { CANONICAL_RATE_HZ } from "./constants";
import { BODY_WINDOW_LAYOUT, concreteShape, type Dim, HAND_FRAME_LAYOUT, HAND_WINDOW_LAYOUT, type TensorLayout } from "./tensors";
import { BODY_SCHEMA_VERSION, HAND_SCHEMA_VERSION, PREPROCESSING_VERSION } from "./versions";
import { bodyActionEncodingProblems, BODY_ACTION_ENCODING } from "./bodyActions/model/contract";

export type ModelTask = "bodyWindow" | "handFrame" | "handWindow";

export type ModelSidecar = {
  modelId: string;
  modelVersion: string;
  task: ModelTask;
  bodySchemaVersion?: number;
  handSchemaVersion?: number;
  preprocessingVersion: number;
  canonicalRateHz: number;
  /** Window: grid stride and length T (static hand models: stride 1, length 1). */
  modelStride: number;
  windowLength: number;
  /** Informational: windowLength · modelStride · 1000 / canonicalRateHz. */
  windowDurationMs?: number;
  bodyJointOrder?: string[];
  handJointOrder?: string[];
  /** Input name → shape with leading "B" (or a fixed batch size) and dtype. */
  inputs: Record<string, { shape: Dim[]; dtype: "float32" }>;
  outputLabels: string[];
  decisionThreshold?: number;
  onnxOpset?: number;
  modelHash?: string;
  trainingMetadata?: Record<string, unknown>;
  inputEncoding?: { name: string };
};

const LAYOUTS: Record<ModelTask, TensorLayout> = {
  bodyWindow: BODY_WINDOW_LAYOUT,
  handFrame: HAND_FRAME_LAYOUT,
  handWindow: HAND_WINDOW_LAYOUT,
};

const sameList = (a: readonly unknown[] | undefined, b: readonly unknown[]) =>
  !!a && a.length === b.length && a.every((v, i) => v === b[i]);

/** Lists every mismatch between a sidecar and THIS preprocessing build. */
export function checkModelCompatibility(s: ModelSidecar): { compatible: boolean; problems: string[] } {
  const problems: string[] = [];
  if (!Object.hasOwn(LAYOUTS, s.task)) return { compatible: false, problems: ["unknown model task"] };
  const encoded = s.inputEncoding !== undefined;
  if (encoded) problems.push(...bodyActionEncodingProblems(s));
  const usesBody = s.task === "bodyWindow" || s.task === "handWindow"; // hand windows carry a body-relative wrist
  const usesHand = s.task !== "bodyWindow";
  if (s.preprocessingVersion !== PREPROCESSING_VERSION) problems.push(`preprocessingVersion ${s.preprocessingVersion} ≠ ${PREPROCESSING_VERSION}`);
  if (usesBody && s.bodySchemaVersion !== BODY_SCHEMA_VERSION) problems.push(`bodySchemaVersion ${s.bodySchemaVersion} ≠ ${BODY_SCHEMA_VERSION}`);
  if (usesHand && s.handSchemaVersion !== HAND_SCHEMA_VERSION) problems.push(`handSchemaVersion ${s.handSchemaVersion} ≠ ${HAND_SCHEMA_VERSION}`);
  if (s.canonicalRateHz !== CANONICAL_RATE_HZ) problems.push(`canonicalRateHz ${s.canonicalRateHz} ≠ ${CANONICAL_RATE_HZ}`);
  if (!(Number.isInteger(s.modelStride) && s.modelStride >= 1)) problems.push(`invalid modelStride ${s.modelStride}`);
  if (!(Number.isInteger(s.windowLength) && s.windowLength >= 1)) problems.push(`invalid windowLength ${s.windowLength}`);
  if (s.task === "bodyWindow" && !sameList(s.bodyJointOrder, CANONICAL_BODY_JOINTS)) problems.push("bodyJointOrder differs");
  if (usesHand && !sameList(s.handJointOrder, CANONICAL_HAND_JOINTS)) problems.push("handJointOrder differs");
  const layouts = encoded && s.inputEncoding?.name === BODY_ACTION_ENCODING ? { input: [30, 64] } : LAYOUTS[s.task];
  if (Object.keys(s.inputs ?? {}).some(name => !Object.hasOwn(layouts, name))) problems.push("unexpected input names");
  for (const [name, layout] of Object.entries(layouts)) {
    const input = s.inputs?.[name];
    if (!input) {
      problems.push(`missing input "${name}"`);
      continue;
    }
    if (input.dtype !== "float32") problems.push(`input "${name}" dtype ${input.dtype} ≠ float32`);
    const expected = concreteShape(layout, s.windowLength);
    if (!Array.isArray(input.shape) || !sameList(input.shape.slice(1), expected)
      || (input.shape[0] !== "B" && input.shape[0] !== 1)) {
      problems.push(`input "${name}" shape differs from [B,${expected.join(",")}] (browser batch = 1)`);
    }
  }
  if (!Array.isArray(s.outputLabels) || s.outputLabels.length === 0) problems.push("no output labels");
  return { compatible: problems.length === 0, problems };
}
