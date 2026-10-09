/**
 * Test helper (not SDK code): deterministic CanonicalHand2D transforms, used to build golden inputs. They act on the
 * image-space points; features are then RECOMPUTED by the normal preprocessing (never patched).
 * Nothing here is random: a caller decides whether and with which parameters to apply them.
 * Validity is re-evaluated by the shared rule for every transformed hand.
 */
import type { Vec2 } from "@/math/types";
import { canonicalHand2D, canonicalHand2DFrame, type CanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2D";
import { HAND_JOINT_INDEX } from "@/perception/canonical/canonicalHandSpec";

const mapPoints = (frame: CanonicalHand2DFrame, f: (p: Vec2) => Vec2): CanonicalHand2DFrame =>
  canonicalHand2DFrame(frame.sampleId, frame.hands.map((h) => canonicalHand2D(h.joints.map(f))));

/**
 * Horizontal image flip: x' = 1 − x, y' = y (the image mirrored about its vertical centre line).
 * Slot order is re-derived by preprocessing from the flipped wrists. No label or side changes:
 * the hand-gesture classes are mirror-invariant by contract.
 */
export function mirrorCanonicalHand2DFrame(frame: CanonicalHand2DFrame): CanonicalHand2DFrame {
  return mapPoints(frame, (p) => ({ x: 1 - p.x, y: p.y }));
}

export type AnisotropicScale = {
  /** Positive, finite scale along image x. */
  sx: number;
  /** Positive, finite scale along image y. */
  sy: number;
  /**
   * Common centre for ALL hands of the frame (one image ⇒ one aspect change, so relative hand
   * geometry scales consistently). Default: mean of the finite wrists — for a single hand, its
   * wrist. Every R1 feature is translation-invariant, so the pivot changes raw coordinates only.
   */
  pivot?: Vec2;
};

/**
 * Simulates a different source aspect ratio: p' = pivot + (sx·(p.x − pivot.x), sy·(p.y − pivot.y)).
 * Only a mechanism — no range or distribution is chosen here, and runtime landmarks are never
 * aspect-corrected.
 */
export function scaleCanonicalHand2DFrame(frame: CanonicalHand2DFrame, scale: AnisotropicScale): CanonicalHand2DFrame {
  const { sx, sy } = scale;
  if (!(Number.isFinite(sx) && sx > 0 && Number.isFinite(sy) && sy > 0)) {
    throw new RangeError(`scaleCanonicalHand2DFrame: sx, sy must be finite and > 0 (got ${sx}, ${sy})`);
  }
  const pivot = scale.pivot ?? meanFiniteWrist(frame);
  return mapPoints(frame, (p) => ({ x: pivot.x + sx * (p.x - pivot.x), y: pivot.y + sy * (p.y - pivot.y) }));
}

function meanFiniteWrist(frame: CanonicalHand2DFrame): Vec2 {
  const wrists = frame.hands
    .map((h) => h.joints[HAND_JOINT_INDEX.wrist])
    .filter((w) => w !== undefined && Number.isFinite(w.x) && Number.isFinite(w.y));
  if (wrists.length === 0) return { x: 0, y: 0 };
  return {
    x: wrists.reduce((a, w) => a + w.x, 0) / wrists.length,
    y: wrists.reduce((a, w) => a + w.y, 0) / wrists.length,
  };
}
