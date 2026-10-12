/**
 * TrackingMode — what the camera is used for, held by one authoritative store (runtime/TrackingModeStore). In V1 it
 * decides which models may run (runtime/capabilities.ts); tracking itself is identical in every mode:
 *
 *   fullBody   Body Actions V1 allowed (readiness-gated) · Hand Gestures V2
 *   upperBody  Body Actions V1 off · Hand Gestures V2
 *   handsOnly  Body Actions V1 off · Hand Gestures V2 (pose still runs: it improves left/right hand assignment)
 *
 * Pure domain vocabulary: no tracker, renderer or runtime imports.
 */
export const TRACKING_MODES = ["fullBody", "upperBody", "handsOnly"] as const;
export type TrackingMode = (typeof TRACKING_MODES)[number];
export const DEFAULT_TRACKING_MODE: TrackingMode = "fullBody";
export const TRACKING_MODE_LABEL: Readonly<Record<TrackingMode, string>> = { fullBody: "Full Body", upperBody: "Upper Body", handsOnly: "Hands Only" };
export const isTrackingMode = (value: unknown): value is TrackingMode => (TRACKING_MODES as readonly unknown[]).includes(value);
