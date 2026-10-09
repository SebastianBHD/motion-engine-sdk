/**
 * One Euro Filter (Casiez, Roussel, Vogel — CHI 2012).
 *
 * A low-pass filter whose cutoff rises with signal speed: heavy smoothing when
 * a joint is (nearly) still → kills jitter; light smoothing during fast motion
 * → low lag. Used by the public output stage before differentiating positions
 * into velocities (a fixed moving average would either lag or stay noisy).
 */
import type { Vec3 } from "@/math/types";

export type OneEuroParams = {
  /** Cutoff (Hz) at zero speed. Lower = smoother at rest, more lag. */
  minCutoff: number;
  /** Cutoff increase per unit of speed (per m/s here). Higher = less lag when moving. */
  beta: number;
  /** Cutoff (Hz) for the derivative estimate. */
  dCutoff: number;
};

const alpha = (cutoffHz: number, dtSec: number) => {
  const tau = 1 / (2 * Math.PI * cutoffHz);
  return 1 / (1 + tau / dtSec);
};

export class OneEuroFilter {
  private x: number | null = null;
  private dx = 0;
  private t = 0;

  constructor(private params: OneEuroParams) {}

  setParams(params: OneEuroParams) {
    this.params = params;
  }

  reset() {
    this.x = null;
    this.dx = 0;
  }

  /** `timeSec` must be non-decreasing. Non-finite input leaves the state untouched. */
  filter(value: number, timeSec: number): number {
    if (!Number.isFinite(value)) return this.x ?? 0;
    if (this.x === null) {
      this.x = value;
      this.dx = 0;
      this.t = timeSec;
      return value;
    }
    const dt = timeSec - this.t;
    if (!(dt > 0)) return this.x;
    this.t = timeSec;
    const { minCutoff, beta, dCutoff } = this.params;
    const rawDx = (value - this.x) / dt;
    this.dx += alpha(dCutoff, dt) * (rawDx - this.dx);
    const cutoff = minCutoff + beta * Math.abs(this.dx);
    this.x += alpha(cutoff, dt) * (value - this.x);
    return this.x;
  }
}

/**
 * Filters a 3D point. The speed driving the adaptive cutoff is the vector
 * speed, shared across axes so a joint moving along one axis is not
 * over-smoothed on the others.
 */
export class OneEuroFilterVec3 {
  private readonly fx: OneEuroFilter;
  private readonly fy: OneEuroFilter;
  private readonly fz: OneEuroFilter;
  private prev: Vec3 | null = null;
  private t = 0;
  private speed = 0;

  constructor(private params: OneEuroParams) {
    this.fx = new OneEuroFilter(params);
    this.fy = new OneEuroFilter(params);
    this.fz = new OneEuroFilter(params);
  }

  setParams(params: OneEuroParams) {
    this.params = params;
  }

  reset() {
    this.fx.reset();
    this.fy.reset();
    this.fz.reset();
    this.prev = null;
    this.speed = 0;
  }

  filter(v: Vec3, timeSec: number): Vec3 {
    if (this.prev && timeSec > this.t) {
      const dt = timeSec - this.t;
      const raw = Math.hypot(v.x - this.prev.x, v.y - this.prev.y, v.z - this.prev.z) / dt;
      if (Number.isFinite(raw)) this.speed += alpha(this.params.dCutoff, dt) * (raw - this.speed);
    }
    // Per-axis filters with the shared vector speed folded into minCutoff.
    const cutoff = this.params.minCutoff + this.params.beta * this.speed;
    const shared: OneEuroParams = { minCutoff: cutoff, beta: 0, dCutoff: this.params.dCutoff };
    this.fx.setParams(shared);
    this.fy.setParams(shared);
    this.fz.setParams(shared);
    const out = { x: this.fx.filter(v.x, timeSec), y: this.fy.filter(v.y, timeSec), z: this.fz.filter(v.z, timeSec) };
    this.prev = { ...v };
    this.t = timeSec;
    return out;
  }
}
