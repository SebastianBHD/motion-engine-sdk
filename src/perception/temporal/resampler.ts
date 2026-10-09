/**
 * Timestamp-based resampling of canonical frames onto grid times (never frame counts).
 *
 * For each channel (a body joint, the body translation, a whole hand) and grid time t,
 * on a PREPARED sequence (see sequence.ts):
 *   i0 = the latest  sample with ts ≤ t whose channel is valid
 *   i1 = the earliest sample with ts ≥ t whose channel is valid
 *   value is valid ⇔ i0 and i1 exist ∧ (ts[i1] − ts[i0]) ≤ maxGapMs
 *                    ∧ (hands) trackId[i0] === trackId[i1]
 *   α = (t − ts[i0]) / (ts[i1] − ts[i0])  (α = 0 when i0 = i1)
 *   value = v0 + (v1 − v0) · α            (per component, float64)
 * Otherwise the channel is invalid at t. Consequences: no extrapolation before the
 * first / after the last valid sample, no bridging of long gaps, no interpolation
 * between two different physical hands, and a sample exactly on t is copied.
 *
 * Invalid channels get zero positions and confidence 0; `valid` is what counts.
 */
import type { Vec3 } from "@/math/types";
import { CANONICAL_BODY_JOINT_COUNT } from "../canonical/canonicalBodySpec";
import type { CanonicalBodyFrame, CanonicalHandFrame, CanonicalPoint } from "../canonical/types";
import { MAX_INTERPOLATION_GAP_MS } from "../constants";

export type Bracket = { i0: number; i1: number; alpha: number };

/** First index with times[i] ≥ t (times ascending). */
function lowerBound(times: readonly number[], t: number): number {
  let lo = 0;
  let hi = times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (times[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** See module docs. `times` must be strictly ascending. */
export function findBracket(
  times: readonly number[],
  isValid: (i: number) => boolean,
  t: number,
  maxGapMs: number,
  sameTrack?: (i0: number, i1: number) => boolean,
): Bracket | null {
  const n = times.length;
  const lb = lowerBound(times, t);
  let i1 = -1;
  for (let i = lb; i < n && times[i] - t <= maxGapMs; i++) {
    if (isValid(i)) {
      i1 = i;
      break;
    }
  }
  if (i1 < 0) return null;
  let i0 = -1;
  for (let i = lb < n && times[lb] === t ? lb : lb - 1; i >= 0 && t - times[i] <= maxGapMs; i--) {
    if (isValid(i)) {
      i0 = i;
      break;
    }
  }
  if (i0 < 0) return null;
  const gap = times[i1] - times[i0];
  if (gap > maxGapMs) return null;
  if (sameTrack && !sameTrack(i0, i1)) return null;
  return { i0, i1, alpha: gap > 0 ? (t - times[i0]) / gap : 0 };
}

const lerpN = (a: number, b: number, alpha: number) => a + (b - a) * alpha;
const lerpV = (a: Vec3, b: Vec3, alpha: number): Vec3 => ({
  x: lerpN(a.x, b.x, alpha),
  y: lerpN(a.y, b.y, alpha),
  z: lerpN(a.z, b.z, alpha),
});

const invalidPoint = (): CanonicalPoint => ({ position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false });

function resamplePoint(
  times: readonly number[],
  get: (i: number) => CanonicalPoint,
  t: number,
  maxGapMs: number,
): CanonicalPoint {
  const b = findBracket(times, (i) => get(i).valid, t, maxGapMs);
  if (!b) return invalidPoint();
  const p0 = get(b.i0);
  const p1 = get(b.i1);
  return {
    position: lerpV(p0.position, p1.position, b.alpha),
    confidence: lerpN(p0.confidence, p1.confidence, b.alpha),
    valid: true,
  };
}

/** Resamples a PREPARED body sequence at `gridTimesMs`. Joints and translation are independent channels. */
export function resampleBodyFrames(
  frames: readonly CanonicalBodyFrame[],
  gridTimesMs: readonly number[],
  maxGapMs: number = MAX_INTERPOLATION_GAP_MS,
): CanonicalBodyFrame[] {
  const times = frames.map((f) => f.timestampMs);
  const sequenceId = frames[0]?.sequenceId ?? "";
  return gridTimesMs.map((t) => ({
    timestampMs: t,
    sequenceId,
    joints: Array.from({ length: CANONICAL_BODY_JOINT_COUNT }, (_, j) =>
      resamplePoint(times, (i) => frames[i].joints[j], t, maxGapMs),
    ),
    translation: resamplePoint(times, (i) => frames[i].translation, t, maxGapMs),
    rejectedReason: null,
  }));
}

/**
 * Resamples a PREPARED single-side hand sequence. The whole hand is one channel
 * (validity is per hand); bracketing samples must belong to the same track.
 * placedInBodyFrame holds only if both bracketing samples were placed.
 */
export function resampleHandFrames(
  frames: readonly CanonicalHandFrame[],
  gridTimesMs: readonly number[],
  side: CanonicalHandFrame["side"],
  maxGapMs: number = MAX_INTERPOLATION_GAP_MS,
): CanonicalHandFrame[] {
  for (const f of frames) if (f.side !== side) throw new Error("resampleHandFrames: mixed hand sides");
  const times = frames.map((f) => f.timestampMs);
  const sequenceId = frames[0]?.sequenceId ?? "";
  return gridTimesMs.map((t): CanonicalHandFrame => {
    const b = findBracket(
      times,
      (i) => frames[i].valid && frames[i].joints !== null,
      t,
      maxGapMs,
      (i0, i1) => frames[i0].trackId === frames[i1].trackId,
    );
    if (!b) return { timestampMs: t, sequenceId, side, valid: false, joints: null, placedInBodyFrame: false, trackId: null };
    const f0 = frames[b.i0];
    const f1 = frames[b.i1];
    const j0 = f0.joints!;
    const j1 = f1.joints!;
    return {
      timestampMs: t,
      sequenceId,
      side,
      valid: true,
      joints: j0.map((p, i) => lerpV(p, j1[i], b.alpha)),
      placedInBodyFrame: f0.placedInBodyFrame && f1.placedInBodyFrame,
      trackId: f0.trackId,
    };
  });
}
