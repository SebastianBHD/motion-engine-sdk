/**
 * Consumer-facing orientation, computed from MEASURED geometry only. Independent of (and never feeding) the model
 * preprocessing: no mirroring, no normalization — plain world/image axes.
 */
import type { Vec2, Vec3 } from "@/math/types";
import { cross, direction, length, normalize, rejectFrom, sub } from "@/math/vec3";
import type { Side } from "./types";

export type PalmFrame = { normal: Vec3; direction: Vec3 };

/**
 * Palm frame from world landmarks (any origin, world axes). direction = wrist → middle-finger base; across =
 * pinky base → index base, made orthogonal to direction; the palm normal is the side the palm faces. For a right hand
 * across × direction points out of the palm; for a left hand the hand is mirrored, so the normal is the opposite.
 */
export function palmFrame(side: Side, wrist: Vec3, indexMcp: Vec3, middleMcp: Vec3, pinkyMcp: Vec3): PalmFrame | null {
  const along = direction(wrist, middleMcp);
  if (!along) return null;
  const across = normalize(rejectFrom(sub(indexMcp, pinkyMcp), along));
  if (!across) return null;
  const n = cross(across, along); // unit: across ⟂ along, both unit
  return { normal: side === "right" ? n : { x: -n.x, y: -n.y, z: -n.z }, direction: along };
}

/** Unit direction a → b in image PIXEL axes (x right, y down) and its angle; null if degenerate. */
export function imageDirection(a: Vec2, b: Vec2, image: { width: number; height: number }): { direction: Vec2; angle: number } | null {
  const dx = (b.x - a.x) * image.width;
  const dy = (b.y - a.y) * image.height;
  const n = Math.hypot(dx, dy);
  if (!Number.isFinite(n) || n < 1e-9) return null;
  return { direction: { x: dx / n, y: dy / n }, angle: Math.atan2(dy, dx) };
}

/**
 * Horizontal facing direction of the torso from the shoulder line (world axes, +X = subject's left, +Y up):
 * forward = (left − right) × up, projected to y = 0. Facing the camera → (0, 0, 1).
 */
export function bodyFacing(leftShoulder: Vec3, rightShoulder: Vec3): Vec3 | null {
  const s = sub(leftShoulder, rightShoulder);
  const f = { x: -s.z, y: 0, z: s.x }; // (left − right) × up, already on the floor plane
  return length(f) > 1e-3 ? normalize(f) : null; // shoulders (nearly) vertically aligned: no horizontal facing
}
