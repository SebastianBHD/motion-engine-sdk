import type { Quat, Vec3 } from "./types";
import { cross, dot, EPSILON, normalize, UNIT_X, UNIT_Y } from "./vec3";

export const IDENTITY: Readonly<Quat> = Object.freeze({ x: 0, y: 0, z: 0, w: 1 });

export const quat = (x = 0, y = 0, z = 0, w = 1): Quat => ({ x, y, z, w });
export const cloneQuat = (q: Quat): Quat => ({ x: q.x, y: q.y, z: q.z, w: q.w });

export const isFiniteQuat = (q: Quat | null | undefined): q is Quat =>
  !!q && Number.isFinite(q.x) && Number.isFinite(q.y) && Number.isFinite(q.z) && Number.isFinite(q.w);

/** Normalized copy; identity when the input is degenerate or not finite. */
export function normalizeQuat(q: Quat): Quat {
  const len = Math.hypot(q.x, q.y, q.z, q.w);
  if (!Number.isFinite(len) || len < EPSILON) return cloneQuat(IDENTITY);
  return { x: q.x / len, y: q.y / len, z: q.z / len, w: q.w / len };
}

/** Hamilton product: the result applies `b` first, then `a`. */
export const mul = (a: Quat, b: Quat): Quat => ({
  x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
  y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
  z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
  w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
});

/** Inverse of a unit quaternion. */
export const conjugate = (q: Quat): Quat => ({ x: -q.x, y: -q.y, z: -q.z, w: q.w });
export const invert = conjugate;

export const dotQuat = (a: Quat, b: Quat): number => a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;

export function fromAxisAngle(axis: Vec3, angle: number): Quat {
  const n = normalize(axis);
  if (!n) return cloneQuat(IDENTITY);
  const s = Math.sin(angle / 2);
  return { x: n.x * s, y: n.y * s, z: n.z * s, w: Math.cos(angle / 2) };
}

export function rotate(q: Quat, v: Vec3): Vec3 {
  // v' = v + 2w(u×v) + 2u×(u×v)
  const u = { x: q.x, y: q.y, z: q.z };
  const t = cross(u, v);
  const t2 = { x: 2 * t.x, y: 2 * t.y, z: 2 * t.z };
  const c = cross(u, t2);
  return { x: v.x + q.w * t2.x + c.x, y: v.y + q.w * t2.y + c.y, z: v.z + q.w * t2.z + c.z };
}

/** Shortest rotation taking unit vector `from` onto unit vector `to`. */
export function fromUnitVectors(from: Vec3, to: Vec3): Quat {
  const d = dot(from, to);
  if (d < -1 + 1e-7) {
    // Opposite vectors: rotate 180° about any axis orthogonal to `from`.
    let axis = cross(UNIT_X, from);
    if (Math.hypot(axis.x, axis.y, axis.z) < 1e-6) axis = cross(UNIT_Y, from);
    return fromAxisAngle(axis, Math.PI);
  }
  const c = cross(from, to);
  return normalizeQuat({ x: c.x, y: c.y, z: c.z, w: 1 + d });
}

/** Angle (radians, 0..π) of the rotation taking `a` to `b`. */
export function angleBetweenQuats(a: Quat, b: Quat): number {
  const d = Math.min(1, Math.abs(dotQuat(a, b)));
  return 2 * Math.acos(d);
}

/** Spherical interpolation along the shortest arc. */
export function slerp(a: Quat, b: Quat, t: number): Quat {
  let bx = b.x, by = b.y, bz = b.z, bw = b.w;
  let cos = dotQuat(a, b);
  if (cos < 0) {
    cos = -cos; bx = -bx; by = -by; bz = -bz; bw = -bw;
  }
  if (cos > 0.9995) {
    return normalizeQuat({
      x: a.x + (bx - a.x) * t,
      y: a.y + (by - a.y) * t,
      z: a.z + (bz - a.z) * t,
      w: a.w + (bw - a.w) * t,
    });
  }
  const theta = Math.acos(cos);
  const sin = Math.sin(theta);
  const wa = Math.sin((1 - t) * theta) / sin;
  const wb = Math.sin(t * theta) / sin;
  return {
    x: a.x * wa + bx * wb,
    y: a.y * wa + by * wb,
    z: a.z * wa + bz * wb,
    w: a.w * wa + bw * wb,
  };
}

/** Moves `from` toward `to` by at most `maxAngle` radians. */
export function rotateTowards(from: Quat, to: Quat, maxAngle: number): Quat {
  const angle = angleBetweenQuats(from, to);
  if (angle <= maxAngle || angle < 1e-6) return cloneQuat(to);
  return slerp(from, to, maxAngle / angle);
}

/**
 * Swing–twist decomposition about a unit `axis`: q = swing · twist, where
 * `twist` rotates purely about `axis`.
 */
export function twistAbout(q: Quat, axis: Vec3): Quat {
  const p = dot({ x: q.x, y: q.y, z: q.z }, axis);
  const twist = { x: axis.x * p, y: axis.y * p, z: axis.z * p, w: q.w };
  const len = Math.hypot(twist.x, twist.y, twist.z, twist.w);
  if (len < EPSILON) return cloneQuat(IDENTITY);
  return { x: twist.x / len, y: twist.y / len, z: twist.z / len, w: twist.w / len };
}
