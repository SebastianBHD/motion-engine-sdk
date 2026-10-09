/**
 * Versions of the ML input contract. The model sees numbers whose meaning is
 * fixed by these three versions; a trained model records them in its sidecar
 * and the runtime refuses a model whose versions differ (see compatibility.ts).
 *
 * BUMP POLICY — bump the matching version for ANY change that alters the
 * numerical meaning, order or shape of a model input:
 *  - BODY_SCHEMA_VERSION: canonical body joint set / order / derived-joint
 *    definitions / body validity rules.
 *  - HAND_SCHEMA_VERSION: canonical hand joint set / order / hand validity.
 *  - PREPROCESSING_VERSION: temporal grid, interpolation / gap rule, window
 *    semantics, origin, scale, yaw, root reference, hand reflection, palm basis,
 *    orientation representation, mask semantics, any constant in constants.ts.
 * Pure refactors that keep every parity fixture (tests/fixtures/preprocessing-v1, tests/fixtures/hand-r1-features-v1) bit-for-bit identical
 * need no bump. A fixture diff without a version bump is a bug.
 */
export const BODY_SCHEMA_VERSION = 1 as const;
export const HAND_SCHEMA_VERSION = 1 as const;
export const PREPROCESSING_VERSION = 1 as const;

export type MLContractVersions = {
  bodySchemaVersion: typeof BODY_SCHEMA_VERSION;
  handSchemaVersion: typeof HAND_SCHEMA_VERSION;
  preprocessingVersion: typeof PREPROCESSING_VERSION;
};

export const ML_CONTRACT_VERSIONS: Readonly<MLContractVersions> = Object.freeze({
  bodySchemaVersion: BODY_SCHEMA_VERSION,
  handSchemaVersion: HAND_SCHEMA_VERSION,
  preprocessingVersion: PREPROCESSING_VERSION,
});

/**
 * Hand-gesture 2D branch (image-space hands; independent of the 3D CanonicalHand above —
 * HAND_SCHEMA_VERSION does NOT describe it). Same bump policy, own fixtures (tests/fixtures/hand-r1-features-v<N>):
 *  - HAND_2D_SCHEMA_VERSION: CanonicalHand2D fields, joint order, coordinate convention, validity rule
 *    and its constants (canonical/canonicalHand2D.ts).
 *  - HAND_2D_PREPROCESSING_VERSION: R1 equations (palm scale, palm frame, orientation, relations,
 *    slot assignment) — preprocessing/hand2DNormalization.ts, hand2DFeatures.ts.
 *  - HAND_GESTURE_FEATURES_VERSION: the static vector layout (size, order, dtype, zero/mask semantics).
 */
export const HAND_2D_SCHEMA_VERSION = 1 as const;
export const HAND_2D_PREPROCESSING_VERSION = 1 as const;
export const HAND_GESTURE_FEATURES_VERSION = 1 as const;

export type HandGesture2DContractVersions = {
  hand2DSchemaVersion: typeof HAND_2D_SCHEMA_VERSION;
  hand2DPreprocessingVersion: typeof HAND_2D_PREPROCESSING_VERSION;
  handGestureFeaturesVersion: typeof HAND_GESTURE_FEATURES_VERSION;
};

export const HAND_GESTURE_2D_CONTRACT_VERSIONS: Readonly<HandGesture2DContractVersions> = Object.freeze({
  hand2DSchemaVersion: HAND_2D_SCHEMA_VERSION,
  hand2DPreprocessingVersion: HAND_2D_PREPROCESSING_VERSION,
  handGestureFeaturesVersion: HAND_GESTURE_FEATURES_VERSION,
});
