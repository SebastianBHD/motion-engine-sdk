/** Synthetic image-space hands (CANONICAL_HAND_JOINTS order, x right, y DOWN) for the hand-gesture 2D tests. */
import type { Vec2 } from "@/math/types";
import { canonicalHand2D, canonicalHand2DFrame, type CanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2D";
import { HAND_GESTURE_FEATURE_LAYOUT } from "@/perception/handGestures/model/hand2DFeatures";

/** Index…pinky MCP x (hand units): middle MCP exactly above the wrist, so the palm axis is exactly −y. */
const FINGER_X = [-0.25, 0, 0.2, 0.38];

/** Open hand, fingers pointing up in the image (−y), in hand units with the wrist at the origin. */
function openHandUnits(): Vec2[] {
  const pts: Vec2[] = [{ x: 0, y: 0 }];
  for (let k = 1; k <= 4; k++) pts.push({ x: -0.25 * k - 0.3, y: -0.3 * k - 0.2 }); // thumb
  for (const x of FINGER_X) for (let j = 0; j < 4; j++) pts.push({ x, y: -1.0 - 0.35 * j }); // index…pinky
  return pts;
}

/** Closed fist with the thumb extended up (a "thumb raised" pose), wrist at the origin. */
function thumbRaisedUnits(): Vec2[] {
  const pts: Vec2[] = [{ x: 0, y: 0 }];
  for (let k = 1; k <= 4; k++) pts.push({ x: -0.35, y: -0.45 * k - 0.4 }); // thumb straight up
  for (const x of FINGER_X) pts.push({ x, y: -1.0 }, { x: x + 0.05, y: -0.8 }, { x: x + 0.05, y: -0.6 }, { x, y: -0.65 });
  return pts;
}

export type HandPlacement = { wrist: Vec2; size?: number; angleDeg?: number; flipX?: boolean; pose?: "open" | "thumbRaised" };

/**
 * Hand in image coordinates. `angleDeg` rotates about the wrist with the standard matrix applied to
 * y-down image axes, i.e. positive = clockwise on screen. `size` = image units per hand unit.
 */
export function imageHand({ wrist, size = 0.05, angleDeg = 0, flipX = false, pose = "open" }: HandPlacement): Vec2[] {
  const a = (angleDeg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  return (pose === "open" ? openHandUnits() : thumbRaisedUnits()).map((p) => {
    const x = (flipX ? -p.x : p.x) * size;
    const y = p.y * size;
    return { x: wrist.x + c * x - s * y, y: wrist.y + s * x + c * y };
  });
}

export const frameOf = (...hands: Vec2[][]): CanonicalHand2DFrame => canonicalHand2DFrame("test", hands.map(canonicalHand2D));

export const translate = (pts: Vec2[], dx: number, dy: number) => pts.map((p) => ({ x: p.x + dx, y: p.y + dy }));
export const scaleAbout = (pts: Vec2[], c: Vec2, k: number) => pts.map((p) => ({ x: c.x + k * (p.x - c.x), y: c.y + k * (p.y - c.y) }));

export const slotBlock = (f: Float32Array, slot: "A" | "B") => {
  const o = HAND_GESTURE_FEATURE_LAYOUT[slot === "A" ? "slotA" : "slotB"];
  return {
    shape: Array.from(f.subarray(o.shape, o.shape + 40)),
    orientation: Array.from(f.subarray(o.orientation, o.orientation + 2)),
    mask: f[o.mask],
  };
};
export const pairBlock = (f: Float32Array) => Array.from(f.subarray(HAND_GESTURE_FEATURE_LAYOUT.pair.offset, HAND_GESTURE_FEATURE_LAYOUT.size));

export function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tol = 1e-5) {
  if (actual.length !== expected.length) throw new Error(`length ${actual.length} ≠ ${expected.length}`);
  for (let i = 0; i < actual.length; i++) {
    if (!(Math.abs(actual[i] - expected[i]) <= tol)) throw new Error(`index ${i}: ${actual[i]} vs ${expected[i]} (tol ${tol})`);
  }
}
