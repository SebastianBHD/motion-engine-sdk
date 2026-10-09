import { CANONICAL_BODY_JOINTS, type CanonicalBodyJoint } from "../../canonical/canonicalBodySpec";
import type { BodyWindow } from "../../windows";

export type JointWindowDiagnostics = {
  validTimesteps: number;
  /** Number of adjacent timestep pairs where this channel's mask is 1 at both ends. */
  adjacentValidPairs: number;
  /** Sum of Euclidean displacements in shoulder-width units, before training standardization. Null if no valid pair exists. */
  movement: number | null;
};
export type BodyWindowDiagnostics = {
  timestepCount: number;
  startMs: number;
  endMs: number;
  shoulderWidthMeters: number;
  joints: Record<CanonicalBodyJoint, JointWindowDiagnostics>;
  root: JointWindowDiagnostics;
};
type JointGroup = { label: string; joints: readonly CanonicalBodyJoint[] };
/** Display-only groupings. All lookups use canonical names, never provider landmark indices. */
export const MODEL_INPUT_JOINT_GROUPS = [
  { label: "Core", joints: ["pelvis", "shoulderCenter", "head"] },
  { label: "Left arm", joints: ["leftShoulder", "leftElbow", "leftWrist"] },
  { label: "Right arm", joints: ["rightShoulder", "rightElbow", "rightWrist"] },
  { label: "Left leg", joints: ["leftHip", "leftKnee", "leftAnkle"] },
  { label: "Right leg", joints: ["rightHip", "rightKnee", "rightAnkle"] },
] as const satisfies readonly JointGroup[];
export const ACTION_DIAGNOSTIC_JOINT_GROUPS = [
  { label: "Clapping-related body joints", joints: ["leftShoulder", "leftElbow", "leftWrist", "rightShoulder", "rightElbow", "rightWrist"] },
  { label: "Staggering-related body joints", joints: ["pelvis", "leftHip", "rightHip", "leftKnee", "rightKnee", "leftAnkle", "rightAnkle"] },
] as const satisfies readonly JointGroup[];

/** Read-only reduction of the EXACT preprocessing tensors supplied to the feature encoder. No smoothing or gap bridging. */
export function summarizeBodyWindow(window: BodyWindow): BodyWindowDiagnostics {
  const { positions, mask, root, rootMask } = window.tensors;
  const T = window.spec.length, J = CANONICAL_BODY_JOINTS.length;
  const channel = (coordinates: Float32Array, validity: Float32Array, stride: number, joint: number): JointWindowDiagnostics => {
    let validTimesteps = 0, adjacentValidPairs = 0, movement = 0;
    for (let t = 0; t < T; t++) {
      const i = t * stride + joint;
      if (validity[i] !== 1) continue;
      validTimesteps++;
      if (t === 0 || validity[i - stride] !== 1) continue;
      const a = i * 3, b = (i - stride) * 3;
      movement += Math.hypot(coordinates[a] - coordinates[b], coordinates[a + 1] - coordinates[b + 1], coordinates[a + 2] - coordinates[b + 2]);
      adjacentValidPairs++;
    }
    return { validTimesteps, adjacentValidPairs, movement: adjacentValidPairs ? movement : null };
  };
  return {
    timestepCount: T,
    startMs: window.timestampsMs[0] - window.anchorMs,
    endMs: window.timestampsMs[T - 1] - window.anchorMs,
    shoulderWidthMeters: window.normalization.scale,
    joints: Object.fromEntries(CANONICAL_BODY_JOINTS.map((name, j) => [name, channel(positions, mask, J, j)])) as BodyWindowDiagnostics["joints"],
    root: channel(root, rootMask, 1, 0),
  };
}
