/**
 * HaGRIDv2 source adapter (offline dataset tooling; not part of the browser runtime).
 *
 *   record JSON ─► hagridRecord (format) ─► hagridAssociation (landmark set ↔ box, geometric)
 *               ─► hagridAdapter (requested boxes → CanonicalHand2DFrame) ─► Hand 2D preprocessing R1
 *
 * Contract: docs/perception/hand-gesture-2d-foundation.md.
 */
export * from "./hagridRecord";
export * from "./hagridLandmarks";
export * from "./hagridAssociation";
export * from "./hagridAdapter";
