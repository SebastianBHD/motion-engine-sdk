/**
 * Static hand-gesture feature vector F (HAND_GESTURE_FEATURES_VERSION 1, preprocessing R1).
 * One sample = one CanonicalHand2DFrame → Float32Array[F]. No time axis.
 *
 * SLOT ASSIGNMENT (from the frame's VALID hands only; invalid hands never occupy a slot):
 *   0 valid hands → both slots and the pair block are zero (masks 0)
 *   1 valid hand  → slot A (always A, never B: one encoding per single-hand sample); B and pair zero
 *   2 valid hands → slot A = smaller wrist image x, slot B = larger (tie: smaller wrist y first, then
 *                   input order). No anatomical side or handedness is used.
 *
 * PAIR BLOCK (both slots valid), s̄ = (s_A + s_B) / 2, o = wrist → middle MCP unit vector (image axes):
 *   relWrist      = (p₀ᴮ − p₀ᴬ) / s̄                         2   image axes (y down), mean-palm units
 *   logScaleRatio = ln(s_B / s_A)                             1
 *   relOrient     = (oᴬ·oᴮ, oᴬ_x·oᴮ_y − oᴬ_y·oᴮ_x)          2   cos / sin of the angle from oᴬ to oᴮ;
 *                                                               +sin = clockwise on screen (y down)
 *   pairMask      = 1                                         1
 * Missing / invalid values are 0. dtype float32, values computed in float64 then rounded once.
 */
import { CANONICAL_HAND_JOINTS, CANONICAL_HAND_JOINT_COUNT } from "../../canonical/canonicalHandSpec";
import type { CanonicalHand2DFrame } from "../../canonical/canonicalHand2D";
import { type Hand2DShape, normalizeHand2D } from "./hand2DNormalization";

const SHAPE = (CANONICAL_HAND_JOINT_COUNT - 1) * 2; // 20 non-wrist joints × (x, y)
const ORIENTATION = 2;
const HAND_MASK = 1;
const SLOT = SHAPE + ORIENTATION + HAND_MASK;
const PAIR = 2 + 1 + 2 + 1;

/** Offsets of every block of F. `size` is the confirmed F. */
export const HAND_GESTURE_FEATURE_LAYOUT = Object.freeze({
  dtype: "float32" as const,
  slotSize: SLOT,
  slotA: Object.freeze({ offset: 0, shape: 0, orientation: SHAPE, mask: SHAPE + ORIENTATION }),
  slotB: Object.freeze({ offset: SLOT, shape: SLOT, orientation: SLOT + SHAPE, mask: SLOT + SHAPE + ORIENTATION }),
  pair: Object.freeze({ offset: 2 * SLOT, relWrist: 2 * SLOT, logScaleRatio: 2 * SLOT + 2, relOrient: 2 * SLOT + 3, mask: 2 * SLOT + 5 }),
  pairSize: PAIR,
  size: 2 * SLOT + PAIR,
});

export const HAND_GESTURE_FEATURE_SIZE = HAND_GESTURE_FEATURE_LAYOUT.size;

/** Human-readable name of every element of F, in order (e.g. "A.shape.indexTip.x", "pair.mask"). */
export const HAND_GESTURE_FEATURE_NAMES: readonly string[] = Object.freeze(
  (["A", "B"] as const).flatMap((slot) => [
    ...CANONICAL_HAND_JOINTS.slice(1).flatMap((j) => [`${slot}.shape.${j}.x`, `${slot}.shape.${j}.y`]),
    `${slot}.orientation.x`,
    `${slot}.orientation.y`,
    `${slot}.mask`,
  ]).concat(["pair.relWrist.x", "pair.relWrist.y", "pair.logScaleRatio", "pair.relOrient.cos", "pair.relOrient.sin", "pair.mask"]),
);

export type HandGestureStaticFeatures = {
  /** Float32Array[HAND_GESTURE_FEATURE_SIZE]. */
  features: Float32Array;
  /** Normalized hands in slot order (null = empty slot). Metadata / debugging. */
  slots: readonly [Hand2DShape | null, Hand2DShape | null];
  /** Index in `frame.hands` of the hand placed in each slot (null = empty slot). */
  slotHandIndices: readonly [number | null, number | null];
  /** Hands of the frame that failed the shared validity rule (not placed in any slot). */
  invalidHands: number;
};

function orderByWristX(shapes: { shape: Hand2DShape; index: number }[]) {
  return [...shapes].sort((a, b) => a.shape.wrist.x - b.shape.wrist.x || a.shape.wrist.y - b.shape.wrist.y || a.index - b.index);
}

function writeSlot(out: Float32Array, base: number, h: Hand2DShape) {
  h.local.forEach((p, i) => {
    out[base + 2 * i] = p.x;
    out[base + 2 * i + 1] = p.y;
  });
  out[base + SHAPE] = h.orientation.x;
  out[base + SHAPE + 1] = h.orientation.y;
  out[base + SHAPE + 2] = 1;
}

export function buildHandGestureStaticFeatures(frame: CanonicalHand2DFrame): HandGestureStaticFeatures {
  const L = HAND_GESTURE_FEATURE_LAYOUT;
  const features = new Float32Array(L.size);
  const normalized = frame.hands.map((h, index) => ({ shape: normalizeHand2D(h), index }));
  const valid = normalized.filter((n): n is { shape: Hand2DShape; index: number } => n.shape !== null);
  const ordered = valid.length === 2 ? orderByWristX(valid) : valid;
  const a = ordered[0]?.shape ?? null;
  const b = ordered[1]?.shape ?? null;
  if (a) writeSlot(features, L.slotA.offset, a);
  if (b) writeSlot(features, L.slotB.offset, b);
  if (a && b) {
    const sMean = (a.palmScale + b.palmScale) / 2;
    const p = L.pair;
    features[p.relWrist] = (b.wrist.x - a.wrist.x) / sMean;
    features[p.relWrist + 1] = (b.wrist.y - a.wrist.y) / sMean;
    features[p.logScaleRatio] = Math.log(b.palmScale / a.palmScale);
    features[p.relOrient] = a.orientation.x * b.orientation.x + a.orientation.y * b.orientation.y;
    features[p.relOrient + 1] = a.orientation.x * b.orientation.y - a.orientation.y * b.orientation.x;
    features[p.mask] = 1;
  }
  return {
    features,
    slots: [a, b],
    slotHandIndices: [ordered[0]?.index ?? null, ordered[1]?.index ?? null],
    invalidHands: frame.hands.length - valid.length,
  };
}
