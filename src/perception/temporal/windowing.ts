/**
 * Temporal windows over the canonical grid. The canonical rate (30 Hz) is fixed
 * by the contract; a MODEL chooses its own sample stride and length:
 *
 *   effective model rate = CANONICAL_RATE_HZ / stride
 *   window ending at grid index e = grid indices [e − (length−1)·stride, …, e − stride, e]
 *   first-to-last span   = (length − 1) · stride · 1000 / CANONICAL_RATE_HZ  ms
 *   nominal duration     =  length      · stride · 1000 / CANONICAL_RATE_HZ  ms
 *
 * e.g. { length: 30, stride: 2 } → 15 Hz, 2000 ms nominal. A window whose first index
 * would be < 0 (not enough session history) does not exist. Windows never span
 * sequences because the grid is per sequence. A window may still contain missing
 * data — that is what the masks are for; it never implies a labelled action.
 */
import { CANONICAL_RATE_HZ } from "../constants";

export type WindowSpec = {
  /** Timesteps T given to the model. */
  length: number;
  /** Canonical grid steps between consecutive timesteps. */
  stride: number;
};

export function assertWindowSpec(spec: WindowSpec): void {
  if (!Number.isInteger(spec.length) || spec.length < 1) throw new Error(`WindowSpec.length must be an integer ≥ 1`);
  if (!Number.isInteger(spec.stride) || spec.stride < 1) throw new Error(`WindowSpec.stride must be an integer ≥ 1`);
}

export const modelRateHz = (spec: WindowSpec) => CANONICAL_RATE_HZ / spec.stride;
export const windowSpanMs = (spec: WindowSpec) => ((spec.length - 1) * spec.stride * 1000) / CANONICAL_RATE_HZ;
export const windowDurationMs = (spec: WindowSpec) => (spec.length * spec.stride * 1000) / CANONICAL_RATE_HZ;

/** Grid indices of the window ending at `endIndex`, oldest first; null if history is insufficient. */
export function windowGridIndices(endIndex: number, spec: WindowSpec): number[] | null {
  assertWindowSpec(spec);
  if (!Number.isInteger(endIndex)) return null;
  const start = endIndex - (spec.length - 1) * spec.stride;
  if (start < 0) return null;
  return Array.from({ length: spec.length }, (_, i) => start + i * spec.stride);
}
