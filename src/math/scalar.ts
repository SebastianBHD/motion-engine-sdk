export const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
export const clamp01 = (v: number): number => clamp(v, 0, 1);

export function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

/** Frame-rate independent exponential blend factor for a rate in 1/s. */
export const expBlend = (ratePerSecond: number, dtSeconds: number): number =>
  1 - Math.exp(-Math.max(0, ratePerSecond) * Math.max(0, dtSeconds));
