/**
 * Body Actions V1 — the frozen output-class table (index = model output index). Pure data, mirrored from the shipped
 * metadata (`outputLabels`); tests/bodyActions/bodyActionLabels.test.ts and the engine (at model load) verify that
 * both agree, so the typed public API can never drift from the model.
 */
export const BODY_ACTIONS_V1_LABELS = Object.freeze([
  "pick up",
  "throw",
  "sit down",
  "stand up",
  "clapping",
  "cheer up",
  "hand waving",
  "kicking something",
  "hopping",
  "jump up",
  "point to something",
  "nod head / bow",
  "salute",
  "put palms together",
  "cross hands in front",
  "staggering",
  "falling down",
] as const);

export type BodyActionLabel = (typeof BODY_ACTIONS_V1_LABELS)[number];
