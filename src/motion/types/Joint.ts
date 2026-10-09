import type { Vec3 } from "@/math/types";

export type { Vec3 };

/**
 * One tracked point in canonical space (see `motion/canonicalCoordinates.ts`).
 *
 * `confidence` ∈ [0, 1]. A joint is *always present* so every MotionFrame has
 * the same fixed shape (tensor-friendly). A joint that was never observed, or
 * whose observation has expired, has confidence 0 — consumers must treat its
 * position as a placeholder, never as a measurement.
 */
export type Joint = {
  position: Vec3;
  confidence: number;
};
