/**
 * Hand 2D normalization R1 (HAND_2D_PREPROCESSING_VERSION 1), one hand. Float64 math.
 * p_i, i = 0…20 in CANONICAL_HAND_JOINTS order, image-normalized (x right, y DOWN).
 *
 * 1. WRIST CENTRING        d_i = p_i − p_0                                  (removes translation)
 * 2. PALM SCALE            s = (|d₅| + |d₉| + |d₁₃| + |d₁₇|) / 4             (removes uniform scale)
 * 3. PALM AXIS             o = d₉ / |d₉|                       wrist → middle MCP, in IMAGE axes
 *                          o⊥ = (−o_y, o_x)    o rotated 90° clockwise on screen: for an upright hand
 *                                              (o = (0, −1)) o⊥ = (1, 0) = image right
 * 4. LOCAL SHAPE           l_i = (d_i · o⊥, d_i · o) / s,  i = 1…20       (removes in-plane rotation)
 *                          local +y runs from the wrist to the middle MCP (l₉ = (0, |d₉|/s)); local +x
 *                          is image-right for an upright hand. The wrist (l₀ = 0) is not emitted.
 * 5. IMAGE ORIENTATION     (o_x, o_y), image axes, y DOWN: fingers up ≈ (0, −1), down ≈ (0, +1).
 *                          This keeps what step 4 removed, so e.g. a hand and the same hand turned
 *                          upside down stay distinguishable.
 *
 * Validity is the shared CanonicalHand2D rule; an invalid hand yields null (→ zeros + mask 0).
 * Not invariant to anisotropic x/y scaling (unknown source aspect): see research/hand-gestures/docs/hand-gestures-v1-design.md §6.
 */
import type { Vec2 } from "@/math/types";
import { type CanonicalHand2D, hand2DPalmScale, norm2 } from "../../canonical/canonicalHand2D";
import { HAND_JOINT_INDEX } from "../../canonical/canonicalHandSpec";

export type Hand2DShape = {
  /** l₁ … l₂₀ (20 points), palm-frame, palm-scale units. */
  local: Vec2[];
  /** Unit wrist → middle MCP direction in image axes (y down). */
  orientation: Vec2;
  /** s, image-normalized units. */
  palmScale: number;
  /** p₀ (image-normalized), used for slot order and relations. */
  wrist: Vec2;
};

const { wrist: W, middleMcp: M } = HAND_JOINT_INDEX;

export function normalizeHand2D(hand: CanonicalHand2D): Hand2DShape | null {
  if (!hand.valid) return null;
  const j = hand.joints;
  const w = j[W];
  const d = j.map((p) => ({ x: p.x - w.x, y: p.y - w.y }));
  const s = hand2DPalmScale(j);
  const axisLen = norm2(d[M]);
  const o = { x: d[M].x / axisLen, y: d[M].y / axisLen };
  const perp = { x: 0 - o.y, y: o.x };
  const local = d.slice(1).map((v) => ({ x: (v.x * perp.x + v.y * perp.y) / s, y: (v.x * o.x + v.y * o.y) / s }));
  return { local, orientation: o, palmScale: s, wrist: { x: w.x, y: w.y } };
}
