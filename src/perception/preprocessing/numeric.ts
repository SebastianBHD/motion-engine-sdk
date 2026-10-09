/**
 * Tiny float64 vector helpers with EXPLICIT formulas, so a NumPy port can mirror
 * them operation by operation (e.g. norm = sqrt(x² + y² + z²), not hypot).
 */
import type { Vec3 } from "@/math/types";

export const sub3 = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
export const add3 = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
export const scale3 = (a: Vec3, s: number): Vec3 => ({ x: a.x * s, y: a.y * s, z: a.z * s });
export const div3 = (a: Vec3, s: number): Vec3 => ({ x: a.x / s, y: a.y / s, z: a.z / s });
export const dot3 = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
export const cross3 = (a: Vec3, b: Vec3): Vec3 => ({
  x: a.y * b.z - a.z * b.y,
  y: a.z * b.x - a.x * b.z,
  z: a.x * b.y - a.y * b.x,
});
export const norm3 = (a: Vec3): number => Math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
export const isFinite3 = (a: Vec3): boolean => Number.isFinite(a.x) && Number.isFinite(a.y) && Number.isFinite(a.z);

/** Median of a non-empty list: sorted ascending; even count → (lower + upper) / 2. */
export function median(values: readonly number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) throw new Error("median of empty list");
  const mid = n >> 1;
  return n % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

/**
 * Rotation about +Y by angle θ, given as (c, s) = (cos θ, sin θ):
 *   x' =  c·x + s·z,   y' = y,   z' = −s·x + c·z
 * With (c, s) = (v.x, v.z) / |v_xz| this maps v's horizontal direction onto +X.
 */
export const rotateYaw = (v: Vec3, c: number, s: number): Vec3 => ({ x: c * v.x + s * v.z, y: v.y, z: -s * v.x + c * v.z });

/** Reflection through the YZ plane (x → 0 − x, so 0 stays +0): anatomical left ⇄ right. */
export const mirrorX = (v: Vec3): Vec3 => ({ x: 0 - v.x, y: v.y, z: v.z });
