/**
 * Plain, serializable math primitives shared by every framework-free layer
 * (tracking types, motion domain, retargeting). No three.js, no React.
 */

export type Vec2 = { x: number; y: number };

export type Vec3 = { x: number; y: number; z: number };

/**
 * Unit quaternion, Hamilton convention. `mul(a, b)` means "apply b, then a"
 * (identical to three.js `a.clone().multiply(b)`).
 */
export type Quat = { x: number; y: number; z: number; w: number };
