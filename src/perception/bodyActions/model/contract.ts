/** Additional, versioned encoding contract; the four Preprocessing V1 tensors stay unchanged. */
export const BODY_ACTION_ENCODING = "bodyActionsFrameFeaturesV1";
export const BODY_ACTION_SPEC = { length: 30, stride: 2 } as const;
export const BODY_ACTION_SHAPE = [1, 30, 64] as const;
export type TrainingStatistics = {
  jointMean: number[][]; jointStd: number[][]; rootMean: number[]; rootStd: number[];
};
export type BodyActionEncoding = {
  name: typeof BODY_ACTION_ENCODING;
  rawValidColumns: number[];
  frameValidityColumns: number[];
  standardization: TrainingStatistics;
};
export const record = (v: unknown): Record<string, unknown> =>
  v !== null && typeof v === "object" && !Array.isArray(v) ? v as Record<string, unknown> : {};
export const equalList = (a: unknown, b: readonly unknown[]) =>
  Array.isArray(a) && a.length === b.length && a.every((x, i) => x === b[i]);

/** Never guesses an encoding from a shape. Unknown encodings fail closed. */
export function bodyActionEncodingProblems(value: unknown): string[] {
  const s = record(value), e = record(s.inputEncoding), st = record(e.standardization);
  const problems: string[] = [];
  const require = (ok: boolean, field: string) => { if (!ok) problems.push(`invalid ${field}`); };
  for (const [k, v] of Object.entries({ task: "bodyWindow", windowLength: 30, modelStride: 2,
    T: 30, featureCount: 64, useRoot: true, modelRateHz: 15, historySeconds: 2, windowDurationMs: 2000,
    numClasses: 17 })) require(s[k] === v, k);
  require(e.name === BODY_ACTION_ENCODING, "inputEncoding.name");
  require(equalList(e.rawValidColumns, Array.from({ length: 16 }, (_, j) => j * 4 + 3)), "rawValidColumns");
  require(equalList(e.frameValidityColumns, Array.from({ length: 15 }, (_, j) => j * 4 + 3)), "frameValidityColumns");
  const vec = (v: unknown, positive: boolean) => Array.isArray(v) && v.length === 3 && v.every(x =>
    typeof x === "number" && Number.isFinite(Math.fround(x)) && (!positive || Math.fround(x) > 0));
  for (const key of ["jointMean", "jointStd"]) {
    const rows = st[key];
    require(Array.isArray(rows) && rows.length === 15 && rows.every(row => vec(row, key === "jointStd")), `standardization.${key}`);
  }
  require(vec(st.rootMean, false), "standardization.rootMean");
  require(vec(st.rootStd, true), "standardization.rootStd");
  const outputs = record(s.outputs), logits = record(outputs.logits);
  require(equalList(Object.keys(outputs), ["logits"]) && equalList(logits.shape, ["B", 17]) && logits.dtype === "float32", "outputs.logits");
  const labels = s.outputLabels;
  require(Array.isArray(labels) && labels.length === 17 && new Set(labels).size === 17 && labels.every(x => typeof x === "string" && x.trim().length > 0), "outputLabels");
  require(Array.isArray(s.classes) && s.classes.length === 17 && s.classes.every((c, i) => {
    const cls = record(c);
    return cls.index === i && Array.isArray(labels) && cls.name === labels[i] && Number.isInteger(cls.ntuAction)
      && cls.ntuCode === `A${String(cls.ntuAction).padStart(3, "0")}`;
  }), "classes (contiguous, matching outputLabels)");
  return problems;
}
