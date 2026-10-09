/**
 * Sequence hygiene before resampling. A sequence = samples sharing one
 * `sequenceId` (runtime session). Nothing temporal ever crosses sequences.
 *
 * prepareSequence rules (deterministic, order-defined):
 *  1. every sample must carry the same sequenceId (else throws — split first);
 *  2. samples with a non-finite timestamp are dropped;
 *  3. stable sort by timestamp ascending;
 *  4. equal timestamps: the LAST one in input order wins (runtime input order is
 *     processing order, so the most recent tracker output is kept).
 */
export type Timed = { timestampMs: number; sequenceId: string };

export function prepareSequence<T extends Timed>(samples: readonly T[]): T[] {
  if (samples.length === 0) return [];
  const id = samples[0].sequenceId;
  for (const s of samples) {
    if (s.sequenceId !== id) throw new Error(`prepareSequence: mixed sequences (${id} vs ${s.sequenceId}); split first`);
  }
  const sorted = samples
    .map((s, i) => ({ s, i }))
    .filter(({ s }) => Number.isFinite(s.timestampMs))
    .sort((a, b) => a.s.timestampMs - b.s.timestampMs || a.i - b.i)
    .map(({ s }) => s);
  const out: T[] = [];
  for (const s of sorted) {
    if (out.length > 0 && out[out.length - 1].timestampMs === s.timestampMs) out[out.length - 1] = s;
    else out.push(s);
  }
  return out;
}

/** Groups samples by sequenceId, in order of first appearance; each group keeps input order. */
export function splitBySequence<T extends Timed>(samples: readonly T[]): Map<string, T[]> {
  const groups = new Map<string, T[]>();
  for (const s of samples) {
    const g = groups.get(s.sequenceId);
    if (g) g.push(s);
    else groups.set(s.sequenceId, [s]);
  }
  return groups;
}
