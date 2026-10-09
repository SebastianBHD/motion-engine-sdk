/**
 * HaGRID landmark order → canonical joint names. HaGRID's `hand_landmarks` are MediaPipe hand
 * landmarks (HaGRID docs: "auto-annotated with MediaPipe landmarks for each hand"); this table names
 * that SOURCE order once, and the adapter maps by name. Nothing outside research/hand-gestures/hagrid sees it.
 */
import type { Vec2 } from "@/math/types";
import { CANONICAL_HAND_JOINTS, type CanonicalHandJoint } from "@/perception/canonical/canonicalHandSpec";

/** Name of the i-th point of a HaGRID landmark set. */
export const HAGRID_HAND_LANDMARK_NAMES = Object.freeze([
  "wrist",
  "thumbCmc",
  "thumbMcp",
  "thumbIp",
  "thumbTip",
  "indexMcp",
  "indexPip",
  "indexDip",
  "indexTip",
  "middleMcp",
  "middlePip",
  "middleDip",
  "middleTip",
  "ringMcp",
  "ringPip",
  "ringDip",
  "ringTip",
  "pinkyMcp",
  "pinkyPip",
  "pinkyDip",
  "pinkyTip",
] as const satisfies readonly CanonicalHandJoint[]);

const SOURCE_POSITION: Record<CanonicalHandJoint, number> = Object.fromEntries(
  HAGRID_HAND_LANDMARK_NAMES.map((name, i) => [name, i]),
) as Record<CanonicalHandJoint, number>;

/** 21 points in HaGRID order → CANONICAL_HAND_JOINTS order (by name). */
export function hagridPointsToCanonicalOrder(points: readonly Vec2[]): Vec2[] {
  return CANONICAL_HAND_JOINTS.map((name) => {
    const p = points[SOURCE_POSITION[name]];
    return { x: p.x, y: p.y };
  });
}
