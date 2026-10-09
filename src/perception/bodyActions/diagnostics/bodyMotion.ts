/**
 * Model-independent motion / completeness diagnostics of ONE Body V1 window (DIAGNOSTIC ONLY).
 *
 * Input: the exact Preprocessing V1 tensors given to the encoder (positions [T,15,3] in shoulder widths relative to
 * shoulderCenter, yaw-normalized; mask [T,15]; root [T,3]; rootMask [T]). Only VALID entries are used; adjacent
 * pairs require both ends valid. Nothing here feeds preprocessing, inference or the acceptance policy.
 *
 * Mirrored operation-by-operation in Python (`research/body-actions/training/body_recording.py::body_motion`); float64
 * math, sums in timestep/joint order, |v| = sqrt(x² + y² + z²).
 */
import { BODY_JOINT_INDEX, CANONICAL_BODY_JOINT_COUNT } from "../../canonical/canonicalBodySpec";
import { CANONICAL_RATE_HZ } from "../../constants";

const J = CANONICAL_BODY_JOINT_COUNT;
const I = BODY_JOINT_INDEX;
/** shoulderCenter is the origin (always 0) and is excluded from pose motion. */
export const UPPER_BODY_JOINTS = [I.head, I.leftShoulder, I.leftElbow, I.leftWrist, I.rightShoulder, I.rightElbow, I.rightWrist] as const;
export const LOWER_BODY_JOINTS = [I.pelvis, I.leftHip, I.leftKnee, I.leftAnkle, I.rightHip, I.rightKnee, I.rightAnkle] as const;
const POSE_JOINTS = [...UPPER_BODY_JOINTS, ...LOWER_BODY_JOINTS].sort((a, b) => a - b);

export type BodyMotionDiagnostics = {
  /** Mean |Δp| per second over all valid adjacent pairs of pose joints (shoulder widths / s). */
  jointSpeed: number | null;
  upperBodySpeed: number | null;
  lowerBodySpeed: number | null;
  /** Mean |Δroot| per second (global motion of the shoulder centre, shoulder widths / s). */
  rootSpeed: number | null;
  /** |root(last valid) − root(first valid)| (shoulder widths). */
  rootDisplacement: number | null;
  /** Mean over pose joints (≥ 2 valid steps) of the RMS distance to the joint's temporal mean (shoulder widths). */
  poseStd: number | null;
  /** Valid fraction of the [T,15] joint mask. */
  jointCompleteness: number;
  lowerBodyCompleteness: number;
  rootCompleteness: number;
  /** Number of valid↔invalid toggles between adjacent timesteps, summed over joints (tracking flicker). */
  maskFlips: number;
  lowerBodyMaskFlips: number;
};

const norm = (x: number, y: number, z: number) => Math.sqrt(x * x + y * y + z * z);

export function bodyMotionDiagnostics(
  tensors: { positions: Float32Array; mask: Float32Array; root: Float32Array; rootMask: Float32Array },
  stride: number,
): BodyMotionDiagnostics {
  const { positions, mask, root, rootMask } = tensors;
  const T = rootMask.length;
  if (positions.length !== T * J * 3 || mask.length !== T * J || root.length !== T * 3) throw new Error("bodyMotionDiagnostics: tensor shape mismatch");
  const dt = stride / CANONICAL_RATE_HZ;
  const pooledSpeed = (joints: readonly number[]) => {
    let sum = 0, pairs = 0;
    for (const j of joints) for (let t = 1; t < T; t++) {
      if (mask[t * J + j] !== 1 || mask[(t - 1) * J + j] !== 1) continue;
      const a = (t * J + j) * 3, b = ((t - 1) * J + j) * 3;
      sum += norm(positions[a] - positions[b], positions[a + 1] - positions[b + 1], positions[a + 2] - positions[b + 2]);
      pairs++;
    }
    return pairs ? sum / (pairs * dt) : null;
  };
  let rootSum = 0, rootPairs = 0, first = -1, last = -1;
  for (let t = 0; t < T; t++) {
    if (rootMask[t] !== 1) continue;
    if (first < 0) first = t;
    last = t;
    if (t > 0 && rootMask[t - 1] === 1) {
      rootSum += norm(root[t * 3] - root[t * 3 - 3], root[t * 3 + 1] - root[t * 3 - 2], root[t * 3 + 2] - root[t * 3 - 1]);
      rootPairs++;
    }
  }
  let stdSum = 0, stdJoints = 0;
  for (const j of POSE_JOINTS) {
    let n = 0, mx = 0, my = 0, mz = 0;
    for (let t = 0; t < T; t++) if (mask[t * J + j] === 1) { const k = (t * J + j) * 3; mx += positions[k]; my += positions[k + 1]; mz += positions[k + 2]; n++; }
    if (n < 2) continue;
    mx /= n; my /= n; mz /= n;
    let v = 0;
    for (let t = 0; t < T; t++) if (mask[t * J + j] === 1) {
      const k = (t * J + j) * 3, dx = positions[k] - mx, dy = positions[k + 1] - my, dz = positions[k + 2] - mz;
      v += dx * dx + dy * dy + dz * dz;
    }
    stdSum += Math.sqrt(v / n);
    stdJoints++;
  }
  const count = (joints: readonly number[]) => { let c = 0; for (let t = 0; t < T; t++) for (const j of joints) c += mask[t * J + j] === 1 ? 1 : 0; return c; };
  const flips = (joints: readonly number[]) => { let c = 0; for (const j of joints) for (let t = 1; t < T; t++) c += mask[t * J + j] !== mask[(t - 1) * J + j] ? 1 : 0; return c; };
  const allJoints = Array.from({ length: J }, (_, j) => j);
  let rootValid = 0;
  for (let t = 0; t < T; t++) rootValid += rootMask[t] === 1 ? 1 : 0;
  return {
    jointSpeed: pooledSpeed(POSE_JOINTS),
    upperBodySpeed: pooledSpeed(UPPER_BODY_JOINTS),
    lowerBodySpeed: pooledSpeed(LOWER_BODY_JOINTS),
    rootSpeed: rootPairs ? rootSum / (rootPairs * dt) : null,
    rootDisplacement: first >= 0 && last > first
      ? norm(root[last * 3] - root[first * 3], root[last * 3 + 1] - root[first * 3 + 1], root[last * 3 + 2] - root[first * 3 + 2]) : null,
    poseStd: stdJoints ? stdSum / stdJoints : null,
    jointCompleteness: T ? count(allJoints) / (T * J) : 0,
    lowerBodyCompleteness: T ? count(LOWER_BODY_JOINTS) / (T * LOWER_BODY_JOINTS.length) : 0,
    rootCompleteness: T ? rootValid / T : 0,
    maskFlips: flips(allJoints),
    lowerBodyMaskFlips: flips(LOWER_BODY_JOINTS),
  };
}
