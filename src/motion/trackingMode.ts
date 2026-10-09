/**
 * TrackingMode — the ONE user choice of what the camera is used for. It drives, from one authoritative store
 * (runtime/TrackingModeStore): what the puppet imitates and how the 3D camera frames it, and which models may run
 * (runtime/capabilities.ts: Body Actions V1 needs fullBody; Hand Gestures run in every mode).
 *
 *   fullBody   puppet imitates everything · full-body camera · Body Actions V1 allowed (readiness-gated)
 *   upperBody  torso, head, arms, hands; legs/root held still · upper-body camera · Body Actions V1 off
 *   handsOnly  hands + fingers on a fixed presentation pose · camera follows the hands · Body Actions V1 off
 *
 * Pure domain vocabulary: no tracker, renderer or runtime imports.
 */
export const TRACKING_MODES = ["fullBody", "upperBody", "handsOnly"] as const;
export type TrackingMode = (typeof TRACKING_MODES)[number];
export const DEFAULT_TRACKING_MODE: TrackingMode = "fullBody";
export const TRACKING_MODE_LABEL: Readonly<Record<TrackingMode, string>> = { fullBody: "Full Body", upperBody: "Upper Body", handsOnly: "Hands Only" };
export const isTrackingMode = (value: unknown): value is TrackingMode => (TRACKING_MODES as readonly unknown[]).includes(value);
