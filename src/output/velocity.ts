/**
 * Consumer-facing velocity: a filtered first derivative of a tracked position.
 *
 *   position ─► One Euro filter (adaptive low-pass: still → strong smoothing, moving → low lag)
 *            ─► finite difference over the REAL frame timestamps
 *            ─► first-order low-pass on the derivative
 *
 * null until two consecutive valid samples exist. `reset()` is called by the output stage on session change, hand
 * track change, invisibility, and gaps longer than MAX_VELOCITY_GAP_MS. Lives downstream of every model input: the
 * perception models never see it (enforced by tests/architecture.test.ts).
 */
import type { Vec3 } from "@/math/types";
import { OneEuroFilterVec3, type OneEuroParams } from "@/motion/smoothing/OneEuroFilter";

/** Longer gaps break the track: the next sample starts a new estimate. */
export const MAX_VELOCITY_GAP_MS = 250;
/** Cutoff of the derivative low-pass. */
export const VELOCITY_CUTOFF_HZ = 4;
/** Position filter for normalized image units. */
export const IMAGE_POSITION_FILTER: OneEuroParams = { minCutoff: 1.5, beta: 0.5, dCutoff: 1 };
/** Position filter for meters. */
export const WORLD_POSITION_FILTER: OneEuroParams = { minCutoff: 1.5, beta: 1, dCutoff: 1 };

const alpha = (cutoffHz: number, dtSec: number) => 1 / (1 + 1 / (2 * Math.PI * cutoffHz * dtSec));

export class VelocityEstimator {
  private readonly filter: OneEuroFilterVec3;
  private last: { p: Vec3; tMs: number } | null = null;
  private v: Vec3 | null = null;

  constructor(params: OneEuroParams) {
    this.filter = new OneEuroFilterVec3(params);
  }

  /** Feeds one sample (ms timestamps, strictly increasing) and returns the current velocity, or null. */
  update(p: Vec3, tMs: number): Vec3 | null {
    if (![p.x, p.y, p.z, tMs].every(Number.isFinite)) {
      this.reset();
      return null;
    }
    if (this.last && (tMs - this.last.tMs > MAX_VELOCITY_GAP_MS || tMs <= this.last.tMs)) this.reset();
    const f = this.filter.filter(p, tMs / 1000);
    if (!this.last) {
      this.last = { p: f, tMs };
      return null;
    }
    const dt = (tMs - this.last.tMs) / 1000;
    const raw = { x: (f.x - this.last.p.x) / dt, y: (f.y - this.last.p.y) / dt, z: (f.z - this.last.p.z) / dt };
    const a = alpha(VELOCITY_CUTOFF_HZ, dt);
    this.v = this.v ? { x: this.v.x + a * (raw.x - this.v.x), y: this.v.y + a * (raw.y - this.v.y), z: this.v.z + a * (raw.z - this.v.z) } : raw;
    this.last = { p: f, tMs };
    return { ...this.v };
  }

  reset(): void {
    this.filter.reset();
    this.last = null;
    this.v = null;
  }
}
