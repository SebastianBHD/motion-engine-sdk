/**
 * PRESENTATION transform for the 2D debug view. This is the only place where
 * "mirror preview" has any effect, and it only moves pixels on screen: the
 * keypoint names (left/right) and every value in RawTrackingFrame/MotionFrame
 * are untouched.
 */
import type { Vec2 } from "@/math/types";

/** Normalized UNMIRRORED image point → canvas pixel, optionally mirrored for display. */
export function toDisplayPoint(p: Vec2, width: number, height: number, mirrored: boolean): Vec2 {
  const u = mirrored ? 1 - p.x : p.x;
  return { x: u * width, y: p.y * height };
}

/** CSS transform for the <video> element that matches `toDisplayPoint`. */
export const videoPresentationTransform = (mirrored: boolean): string => (mirrored ? "scaleX(-1)" : "none");
