/**
 * The shared preprocessing entry points: canonical frames of ONE sequence →
 * resampled grid → normalized, masked float32 tensors. Identical for every source;
 * a Python port implements exactly these steps (see docs/perception/phase-1.5.md).
 */
import type { CanonicalBodyFrame, CanonicalHandFrame, CanonicalSide } from "./canonical/types";
import { CANONICAL_RATE_HZ, MAX_INTERPOLATION_GAP_MS } from "./constants";
import { type BodyNormalization, normalizeBodyWindow } from "./preprocessing/bodyNormalization";
import { normalizeHandWindow } from "./preprocessing/handNormalization";
import { gridTimeMs } from "./temporal/grid";
import { resampleBodyFrames, resampleHandFrames } from "./temporal/resampler";
import { prepareSequence } from "./temporal/sequence";
import { type WindowSpec, windowGridIndices } from "./temporal/windowing";
import { ML_CONTRACT_VERSIONS, type MLContractVersions } from "./versions";

export type WindowPlacement = {
  sequenceId: string;
  anchorMs: number;
  spec: WindowSpec;
  /** Grid indices of the T timesteps, oldest first. */
  gridIndices: number[];
  timestampsMs: number[];
};

export type BodyWindow = WindowPlacement & {
  versions: MLContractVersions;
  normalization: BodyNormalization;
  /** Fraction of timesteps with a valid origin (shoulderCenter) in a usable window. */
  fill: number;
  tensors: { positions: Float32Array; mask: Float32Array; root: Float32Array; rootMask: Float32Array };
};

export type HandWindow = WindowPlacement & {
  versions: MLContractVersions;
  /** Anatomical side of the source hand (the tensors are canonical right-handed). */
  side: CanonicalSide;
  /** Fraction of timesteps with handMask = 1. */
  fill: number;
  palmScale: number[];
  tensors: {
    local: Float32Array;
    orientation: Float32Array;
    handMask: Float32Array;
    wrist: Float32Array;
    wristMask: Float32Array;
  };
};

function place(sequenceId: string, anchorMs: number, endIndex: number, spec: WindowSpec): WindowPlacement | null {
  const gridIndices = windowGridIndices(endIndex, spec);
  if (!gridIndices) return null;
  return {
    sequenceId,
    anchorMs,
    spec: { ...spec },
    gridIndices,
    timestampsMs: gridIndices.map((k) => gridTimeMs(anchorMs, k, CANONICAL_RATE_HZ)),
  };
}

/**
 * Body window ending at grid index `endIndex` of the sequence anchored at `anchorMs`.
 * `frames` are raw canonical frames of that one sequence (any order; prepared here).
 * Null when the session history is too short for the window.
 */
export function buildBodyWindow(
  frames: readonly CanonicalBodyFrame[],
  anchorMs: number,
  endIndex: number,
  spec: WindowSpec,
): BodyWindow | null {
  const prepared = prepareSequence(frames);
  const placement = place(prepared[0]?.sequenceId ?? "", anchorMs, endIndex, spec);
  if (!placement) return null;
  const resampled = resampleBodyFrames(prepared, placement.timestampsMs, MAX_INTERPOLATION_GAP_MS);
  const arrays = normalizeBodyWindow(resampled);
  const n = arrays.normalization;
  const valid = n.usable ? n.origins.filter((o) => o !== null).length : 0;
  return {
    ...placement,
    versions: { ...ML_CONTRACT_VERSIONS },
    normalization: n,
    fill: placement.gridIndices.length ? valid / placement.gridIndices.length : 0,
    tensors: { positions: arrays.positions, mask: arrays.mask, root: arrays.root, rootMask: arrays.rootMask },
  };
}

/**
 * Hand window of one side over the SAME grid timesteps as `body` (pass the body window
 * of the same sequence/end/spec to get the body-relative wrist; null → wristMask = 0).
 */
export function buildHandWindow(
  frames: readonly CanonicalHandFrame[],
  side: CanonicalSide,
  anchorMs: number,
  endIndex: number,
  spec: WindowSpec,
  body: BodyWindow | null,
): HandWindow | null {
  const prepared = prepareSequence(frames);
  const sequenceId = prepared[0]?.sequenceId ?? body?.sequenceId ?? "";
  const placement = place(sequenceId, anchorMs, endIndex, spec);
  if (!placement) return null;
  if (
    body &&
    (body.sequenceId !== sequenceId ||
      body.anchorMs !== anchorMs ||
      body.gridIndices.length !== placement.gridIndices.length ||
      body.gridIndices.some((k, i) => k !== placement.gridIndices[i]))
  ) {
    throw new Error("buildHandWindow: body window covers different timesteps");
  }
  const resampled = resampleHandFrames(prepared, placement.timestampsMs, side, MAX_INTERPOLATION_GAP_MS);
  const arrays = normalizeHandWindow(resampled, body ? body.normalization : null);
  const present = arrays.handMask.reduce((a, b) => a + b, 0);
  return {
    ...placement,
    versions: { ...ML_CONTRACT_VERSIONS },
    side,
    fill: arrays.T ? present / arrays.T : 0,
    palmScale: arrays.palmScale,
    tensors: {
      local: arrays.local,
      orientation: arrays.orientation,
      handMask: arrays.handMask,
      wrist: arrays.wrist,
      wristMask: arrays.wristMask,
    },
  };
}
