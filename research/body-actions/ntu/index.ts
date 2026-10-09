/**
 * NTU RGB+D 60 source adapter (offline dataset tooling; not part of the browser runtime).
 *
 *   .skeleton text ─► ntuParser (raw NTU structures) ─► ntuBodySelection (one performer per
 *   recording) ─► ntuAdapter (Kinect → CanonicalBodyFrame) ─► Preprocessing V1 (unchanged)
 *
 * Contract: research/body-actions/docs/ntu-adapter-v1.md.
 */
export * from "./ntuJoints";
export type * from "./ntuTypes";
export * from "./ntuParser";
export * from "./ntuBodyTracks";
export * from "./ntuBodySelection";
export * from "./ntuAdapter";
