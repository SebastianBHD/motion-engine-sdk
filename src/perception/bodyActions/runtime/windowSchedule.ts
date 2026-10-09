/**
 * Body V1 window identity and cadence, derived ONLY from the frozen temporal contract:
 *
 *   canonical grid 30 Hz · T = 30 timesteps · stride 2 grid steps (15 Hz model rate)
 *   window ending at grid index e covers e − 58, e − 56, …, e   (1.933 s first-to-last, 2.0 s nominal)
 *
 * Live windows end on EVEN grid indices (fixed 15 Hz phase), so a new unique window exists every 2 grid steps
 * = 66.7 ms → at most 15 unique windows per second. Inference cadence is expressed as "every k-th unique window"
 * (k = windowStep): the evaluated set {e : (e / 2) mod k = 0} is a property of the grid, not of timers.
 */
import { BODY_ACTION_SPEC } from "@/perception/bodyActions/model/contract";
import { CANONICAL_RATE_HZ } from "@/perception/constants";

/** Grid steps between two consecutive unique live windows (= the model stride: fixed 15 Hz phase). */
export const WINDOW_GRID_STEP = BODY_ACTION_SPEC.stride;
/** Smallest end index whose window fits entirely in the session. */
export const FIRST_FULL_WINDOW_END = (BODY_ACTION_SPEC.length - 1) * BODY_ACTION_SPEC.stride;
/** Upper bound of unique model windows per second (15). */
export const MAX_UNIQUE_WINDOWS_HZ = CANONICAL_RATE_HZ / WINDOW_GRID_STEP;
export const WINDOW_STEP_RANGE = [1, 15] as const;

export type BodyWindowIdentity = {
  sessionId: string;
  endGridIndex: number;
  /** `${sessionId}:${endGridIndex}` */
  key: string;
};
export const windowIdentity = (sessionId: string, endGridIndex: number): BodyWindowIdentity =>
  ({ sessionId, endGridIndex, key: `${sessionId}:${endGridIndex}` });

/** Newest even end index at or before the newest grid index (fixed 15 Hz phase). */
export const latestAvailableEnd = (latestGridIndex: number) =>
  latestGridIndex < 0 ? -1 : Math.floor(latestGridIndex / WINDOW_GRID_STEP) * WINDOW_GRID_STEP;

/** Newest window end that is an inference target for cadence k (every k-th unique window). */
export const latestTargetEnd = (availableEnd: number, windowStep: number) =>
  availableEnd < 0 ? -1 : Math.floor(availableEnd / (WINDOW_GRID_STEP * windowStep)) * WINDOW_GRID_STEP * windowStep;

export const isTargetEnd = (end: number, windowStep: number) => end % (WINDOW_GRID_STEP * windowStep) === 0;

/** Smallest k whose rate 15/k does not exceed the requested rate. */
export function windowStepForHz(hz: number): number {
  if (!Number.isFinite(hz) || hz <= 0) throw new Error("Inference rate must be a positive number");
  const k = Math.ceil(MAX_UNIQUE_WINDOWS_HZ / hz - 1e-9);
  return Math.min(WINDOW_STEP_RANGE[1], Math.max(WINDOW_STEP_RANGE[0], k));
}
export const hzForWindowStep = (k: number) => MAX_UNIQUE_WINDOWS_HZ / k;
