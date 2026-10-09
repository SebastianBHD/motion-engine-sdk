import type { Quat, Vec3 } from "./types";
import { cross, normalize, rejectFrom } from "./vec3";

/**
 * Orientation built from two directions. Column 0 = normalized `primary`,
 * column 1 = `secondary` made orthogonal to it, column 2 = col0 × col1.
 *
 * Two frames built with the *same* recipe (same meaning for primary and
 * secondary) can be compared: `mul(target, invert(rest))` is the world-space
 * rotation that carries the rest configuration onto the target one. This is
 * how retargeting avoids assuming anything about bone-local axes.
 *
 * Returns `null` if the directions are degenerate or nearly parallel.
 */
export function frameFromDirections(primary: Vec3, secondary: Vec3, minSine = 1e-3): Quat | null {
  const e0 = normalize(primary);
  if (!e0) return null;
  const s = normalize(secondary);
  if (!s) return null;
  const rejected = rejectFrom(s, e0);
  if (Math.hypot(rejected.x, rejected.y, rejected.z) < minSine) return null;
  const e1 = normalize(rejected);
  if (!e1) return null;
  const e2 = cross(e0, e1);
  return quatFromBasis(e0, e1, e2);
}

/** Quaternion of the rotation matrix with columns (c0, c1, c2) — must be orthonormal, right-handed. */
export function quatFromBasis(c0: Vec3, c1: Vec3, c2: Vec3): Quat {
  const m00 = c0.x, m10 = c0.y, m20 = c0.z;
  const m01 = c1.x, m11 = c1.y, m21 = c1.z;
  const m02 = c2.x, m12 = c2.y, m22 = c2.z;
  const trace = m00 + m11 + m22;
  let x: number, y: number, z: number, w: number;
  if (trace > 0) {
    const s = 0.5 / Math.sqrt(trace + 1);
    w = 0.25 / s;
    x = (m21 - m12) * s;
    y = (m02 - m20) * s;
    z = (m10 - m01) * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = 2 * Math.sqrt(1 + m00 - m11 - m22);
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = 2 * Math.sqrt(1 + m11 - m00 - m22);
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = 2 * Math.sqrt(1 + m22 - m00 - m11);
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  const len = Math.hypot(x, y, z, w);
  return { x: x / len, y: y / len, z: z / len, w: w / len };
}

