export type RankedAction = { index: number; label: string; probability: number };
export type RawPrediction = {
  timestampMs: number;
  logits: Float32Array;
  probabilities: number[];
  ranked: RankedAction[];
};
export function softmax(logits: ArrayLike<number>): number[] {
  const values = Array.from(logits);
  if (!values.length || !values.every(Number.isFinite)) throw new Error("Empty/non-finite logits");
  const max = Math.max(...values);
  const exp = values.map(x => Math.exp(x - max));
  const total = exp.reduce((sum, x) => sum + x, 0);
  return exp.map(x => x / total);
}
export function topK(probabilities: readonly number[], labels: readonly string[], k = 5): RankedAction[] {
  return probabilities.map((probability, index) => ({ index, label: labels[index], probability }))
    .sort((a, b) => b.probability - a.probability || a.index - b.index).slice(0, k);
}
export function rawPrediction(data: unknown, dims: readonly number[], labels: readonly string[], timestampMs: number): RawPrediction {
  if (!(data instanceof Float32Array) || data.length !== 17 || labels.length !== 17 || dims.length !== 2 || dims[0] !== 1 || dims[1] !== 17) {
    throw new Error("Invalid model output: expected float32 logits [1,17]");
  }
  const probabilities = softmax(data);
  return { timestampMs, logits: data, probabilities, ranked: topK(probabilities, labels, 17) };
}
