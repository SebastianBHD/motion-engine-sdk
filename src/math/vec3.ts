import type { Vec3 } from "./types";

export const EPSILON = 1e-9;

export const vec3 = (x = 0, y = 0, z = 0): Vec3 => ({ x, y, z });
export const UNIT_X: Readonly<Vec3> = Object.freeze(vec3(1, 0, 0));
export const UNIT_Y: Readonly<Vec3> = Object.freeze(vec3(0, 1, 0));
export const UNIT_Z: Readonly<Vec3> = Object.freeze(vec3(0, 0, 1));

export const add = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
export const sub = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
export const scale = (a: Vec3, s: number): Vec3 => ({ x: a.x * s, y: a.y * s, z: a.z * s });
export const dot = (a: Vec3, b: Vec3): number => a.x * b.x + a.y * b.y + a.z * b.z;
export const cross = (a: Vec3, b: Vec3): Vec3 => ({
  x: a.y * b.z - a.z * b.y,
  y: a.z * b.x - a.x * b.z,
  z: a.x * b.y - a.y * b.x,
});
export const length = (a: Vec3): number => Math.hypot(a.x, a.y, a.z);
export const distance = (a: Vec3, b: Vec3): number => length(sub(a, b));
export const lerp = (a: Vec3, b: Vec3, t: number): Vec3 => ({
  x: a.x + (b.x - a.x) * t,
  y: a.y + (b.y - a.y) * t,
  z: a.z + (b.z - a.z) * t,
});
export const midpoint = (a: Vec3, b: Vec3): Vec3 => lerp(a, b, 0.5);

export const isFiniteVec3 = (a: Vec3 | null | undefined): a is Vec3 =>
  !!a && Number.isFinite(a.x) && Number.isFinite(a.y) && Number.isFinite(a.z);

/** Unit vector, or `null` when the input is (near) zero or not finite. */
export function normalize(a: Vec3): Vec3 | null {
  const len = length(a);
  if (!Number.isFinite(len) || len < EPSILON) return null;
  return scale(a, 1 / len);
}

/** Direction from `from` to `to`, or `null` if the points coincide. */
export const direction = (from: Vec3, to: Vec3): Vec3 | null => normalize(sub(to, from));

/** Component of `v` orthogonal to the unit vector `axis`. */
export const rejectFrom = (v: Vec3, axis: Vec3): Vec3 => sub(v, scale(axis, dot(v, axis)));

