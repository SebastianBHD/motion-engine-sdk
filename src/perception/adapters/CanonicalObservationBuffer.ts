/**
 * Live, session-aware history of canonical frames built from MotionObservations,
 * so the latest window can be produced at any time. The action observer and the
 * optional foundation inspector feed instances from MotionStore observations.
 *
 * Equivalence guarantee: for any window whose span fits in the retention, the
 * result equals buildBodyWindow / buildHandWindow over the WHOLE session (same
 * anchor = first observation of the session; pruning keeps every sample the
 * resampler could bracket with). A new sessionId clears everything.
 */
import type { MotionObservation } from "@/motion/types";
import { canonicalBodyFromObservation } from "./runtimeBodyAdapter";
import { canonicalHandFromObservation } from "./runtimeHandAdapter";
import type { CanonicalBodyFrame, CanonicalHandFrame, CanonicalSide } from "../canonical/types";
import { CANONICAL_RATE_HZ, MAX_INTERPOLATION_GAP_MS } from "../constants";
import { gridTimeMs, lastGridIndexAtOrBefore } from "../temporal/grid";
import { type WindowSpec, windowSpanMs } from "../temporal/windowing";
import { type BodyWindow, buildBodyWindow, buildHandWindow, type HandWindow } from "../windows";

export class CanonicalObservationBuffer {
  private sequenceId: string | null = null;
  private anchor = 0;
  private last = -Infinity;
  private body: CanonicalBodyFrame[] = [];
  private hands: Record<CanonicalSide, CanonicalHandFrame[]> = { left: [], right: [] };

  /** @param retentionMs history kept behind the newest sample. */
  constructor(readonly retentionMs = 4000) {}

  push(obs: MotionObservation): void {
    if (obs.sessionId !== this.sequenceId) this.reset(obs.sessionId, obs.timestamp);
    this.body.push(canonicalBodyFromObservation(obs));
    this.hands.left.push(canonicalHandFromObservation(obs, "left"));
    this.hands.right.push(canonicalHandFromObservation(obs, "right"));
    if (obs.timestamp > this.last) this.last = obs.timestamp;
    const keepFrom = this.last - this.retentionMs;
    const prune = <T extends { timestampMs: number }>(xs: T[]) => {
      let i = 0;
      while (i < xs.length && xs[i].timestampMs < keepFrom) i++;
      return i > 0 ? xs.slice(i) : xs;
    };
    this.body = prune(this.body);
    this.hands.left = prune(this.hands.left);
    this.hands.right = prune(this.hands.right);
  }

  get session(): { sequenceId: string; anchorMs: number; lastMs: number } | null {
    return this.sequenceId === null ? null : { sequenceId: this.sequenceId, anchorMs: this.anchor, lastMs: this.last };
  }

  /** Newest grid index at or before the newest observation (−1 when empty). */
  latestEndIndex(): number {
    return this.sequenceId === null ? -1 : lastGridIndexAtOrBefore(this.anchor, this.last, CANONICAL_RATE_HZ);
  }

  private checkRetention(spec: WindowSpec) {
    const needed = windowSpanMs(spec) + 1000 / CANONICAL_RATE_HZ + MAX_INTERPOLATION_GAP_MS;
    if (needed > this.retentionMs) throw new Error(`window needs ${needed} ms of history; retention is ${this.retentionMs} ms`);
  }

  bodyWindow(spec: WindowSpec, endIndex = this.latestEndIndex()): BodyWindow | null {
    this.checkRetention(spec);
    if (this.sequenceId === null || endIndex < 0) return null;
    return buildBodyWindow(this.body, this.anchor, endIndex, spec);
  }

  /**
   * Timestamp of the FIRST observation at or after grid time `endIndex` (null if none has arrived yet).
   * It is the earliest moment the window ending at `endIndex` can be built live.
   */
  causalCutoffMs(endIndex: number): number | null {
    if (this.sequenceId === null || endIndex < 0) return null;
    const t = gridTimeMs(this.anchor, endIndex, CANONICAL_RATE_HZ);
    let cutoff: number | null = null;
    for (const f of this.body) if (f.timestampMs >= t && (cutoff === null || f.timestampMs < cutoff)) cutoff = f.timestampMs;
    return cutoff;
  }

  /**
   * Deterministic live window: buildBodyWindow over the session's frames with timestamp ≤ causalCutoffMs(endIndex).
   * The result depends ONLY on the observation stream and `endIndex` — never on when it is called — so the
   * scheduler's polling period cannot change model input. (bodyWindow() uses every frame received so far: its
   * trailing timesteps can change as later observations arrive.) Null if the cutoff observation has not arrived.
   */
  causalBodyWindow(spec: WindowSpec, endIndex: number): { window: BodyWindow | null; cutoffMs: number; frameCount: number } | null {
    this.checkRetention(spec);
    const cutoffMs = this.causalCutoffMs(endIndex);
    if (cutoffMs === null) return null;
    const frames = this.body.filter((f) => f.timestampMs <= cutoffMs);
    return { window: buildBodyWindow(frames, this.anchor, endIndex, spec), cutoffMs, frameCount: frames.length };
  }

  /** Copy of the retained canonical body frames (diagnostic recording pre-roll). */
  bodyFrames(): CanonicalBodyFrame[] {
    return this.body.slice();
  }

  handWindow(side: CanonicalSide, spec: WindowSpec, body: BodyWindow | null, endIndex = this.latestEndIndex()): HandWindow | null {
    this.checkRetention(spec);
    if (this.sequenceId === null || endIndex < 0) return null;
    return buildHandWindow(this.hands[side], side, this.anchor, endIndex, spec, body);
  }

  /** Latest canonical frames (debug inspection). */
  latest(): { body: CanonicalBodyFrame | null; left: CanonicalHandFrame | null; right: CanonicalHandFrame | null } {
    const at = <T>(xs: T[]) => xs[xs.length - 1] ?? null;
    return { body: at(this.body), left: at(this.hands.left), right: at(this.hands.right) };
  }

  clear(): void {
    this.sequenceId = null;
    this.body = [];
    this.hands = { left: [], right: [] };
    this.last = -Infinity;
  }

  private reset(sequenceId: string, anchorMs: number) {
    this.clear();
    this.sequenceId = sequenceId;
    this.anchor = anchorMs;
  }
}
