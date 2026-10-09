/**
 * The canonical timeline: grid point k of a sequence is
 *
 *   gridTimeMs(anchor, k) = anchorMs + (k * 1000) / rateHz        (float64, exactly this expression)
 *
 * anchorMs = timestamp of the FIRST sample of the sequence (runtime: first observation
 * of the session; datasets: frame 0). Anchoring to the sequence — not to whichever
 * samples are still buffered — makes a live ring buffer and an offline pass over the
 * whole sequence produce identical grids. A 30 Hz source with timestamps i·1000/30
 * lands exactly on the grid (resampling is then the identity).
 */
import { CANONICAL_RATE_HZ } from "../constants";

export const gridTimeMs = (anchorMs: number, k: number, rateHz: number = CANONICAL_RATE_HZ): number =>
  anchorMs + (k * 1000) / rateHz;

/** Largest k ≥ 0 with gridTimeMs(anchor, k) ≤ tMs, or −1 if tMs precedes the anchor. */
export function lastGridIndexAtOrBefore(anchorMs: number, tMs: number, rateHz: number = CANONICAL_RATE_HZ): number {
  if (!(tMs >= anchorMs)) return -1;
  let k = Math.floor(((tMs - anchorMs) * rateHz) / 1000);
  // Guard float rounding of the estimate in both directions (exact definition above wins).
  while (gridTimeMs(anchorMs, k + 1, rateHz) <= tMs) k++;
  while (k >= 0 && gridTimeMs(anchorMs, k, rateHz) > tMs) k--;
  return k;
}
