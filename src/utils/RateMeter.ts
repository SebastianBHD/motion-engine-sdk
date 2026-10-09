/**
 * Measures event rate (events/s over a sliding window) and duration statistics.
 * Values are only ever derived from real `performance.now()` samples.
 */
export class RateMeter {
  private readonly stamps: number[] = [];
  private lastDuration = 0;
  private meanDuration = 0;
  private samples = 0;

  constructor(private readonly windowMs = 1000) {}

  /** Records one event at `now` with an optional measured duration in ms. */
  tick(now: number, durationMs?: number): void {
    this.stamps.push(now);
    this.prune(now);
    if (durationMs !== undefined && Number.isFinite(durationMs)) {
      this.lastDuration = durationMs;
      this.samples++;
      // Exponential moving mean, ~30-sample memory once warmed up.
      const k = Math.max(1 / this.samples, 1 / 30);
      this.meanDuration += (durationMs - this.meanDuration) * k;
    }
  }

  rate(now: number): number {
    this.prune(now);
    if (this.stamps.length < 2) return 0;
    const span = now - this.stamps[0];
    return span > 0 ? (this.stamps.length * 1000) / Math.max(span, this.windowMs * 0.5) : 0;
  }

  get lastDurationMs(): number {
    return this.lastDuration;
  }

  get meanDurationMs(): number {
    return this.meanDuration;
  }

  reset(): void {
    this.stamps.length = 0;
    this.lastDuration = 0;
    this.meanDuration = 0;
    this.samples = 0;
  }

  private prune(now: number) {
    while (this.stamps.length && now - this.stamps[0] > this.windowMs) this.stamps.shift();
  }
}
