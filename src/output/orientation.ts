/**
 * Consumer-facing orientation, computed from MEASURED geometry only. Independent of (and never feeding) the model
 * preprocessing: no mirroring, no normalization — plain world/image axes.
 */
import type { Vec2, Vec3 } from "@/math/types";
import type { Side } from "./types";

const sub = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const dot = (a: Vec3, b: Vec3) => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a: Vec3, b: Vec3): Vec3 => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const norm = (a: Vec3) => Math.hypot(a.x, a.y, a.z);
const unit = (a: Vec3, minLength = 1e-6): Vec3 | null => {
  const n = norm(a);
  return Number.isFinite(n) && n > minLength ? { x: a.x / n, y: a.y / n, z: a.z / n } : null;
};

export type PalmFrame = { normal: Vec3; direction: Vec3 };

/**
 * Palm frame from world landmarks (any origin, world axes). direction = wrist → middle-finger base; across =
 * pinky base → index base, made orthogonal to direction; the palm normal is the side the palm faces. For a right hand
 * across × direction points out of the palm; for a left hand the hand is mirrored, so the normal is the opposite.
 */
export function palmFrame(side: Side, wrist: Vec3, indexMcp: Vec3, middleMcp: Vec3, pinkyMcp: Vec3): PalmFrame | null {
  const direction = unit(sub(middleMcp, wrist));
  if (!direction) return null;
  const a = sub(indexMcp, pinkyMcp);
  const acrossRaw = sub(a, { x: direction.x * dot(a, direction), y: direction.y * dot(a, direction), z: direction.z * dot(a, direction) });
  const across = unit(acrossRaw);
  if (!across) return null;
  const n = cross(across, direction);
  const normal = side === "right" ? n : { x: -n.x, y: -n.y, z: -n.z };
  return { normal: unit(normal) ?? normal, direction };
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
  const f = { x: -s.z, y: 0, z: s.x };
  return unit(f, 1e-3);
}
