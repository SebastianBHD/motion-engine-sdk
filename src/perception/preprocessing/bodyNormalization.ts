/**
 * Body window normalization (PREPROCESSING_VERSION 1). Input: T resampled
 * CanonicalBodyFrames of ONE window. Notation: X[t][j] joint positions, valid[t][j],
 * L/R = left/right shoulder, O[t] = shoulderCenter, τ[t] = translation.
 *
 * 1. SCALE (one per window). Samples: t where L, R valid and
 *      w_t = |L_t − R_t| ∈ [MIN_SHOULDER_WIDTH_M, MAX_SHOULDER_WIDTH_M]   (3D, yaw-invariant)
 *    Usable ⇔ #samples ≥ ceil(MIN_SCALE_SAMPLE_FRACTION · T). scale = median(w_t).
 * 2. YAW (one per window; pitch/roll are NOT normalized). Over the same samples:
 *      S = Σ_t (L_t − R_t)            (timestep order)
 *      h = sqrt(S.x² + S.z²)
 *      if h ≥ MIN_YAW_HORIZONTAL_RATIO · n · scale:  c = S.x / h, s = S.z / h
 *      else:                                         c = 1,       s = 0   (yaw undefined)
 *      R(v) = (c·v.x + s·v.z, v.y, −s·v.x + c·v.z)    → shoulder line onto +X
 *    yawRad = atan2(s, c) is metadata only.
 * 3. LOCAL POSE (origin = shoulderCenter per timestep):
 *      P[t][j] = R(X[t][j] − O[t]) / scale
 *      mask[t][j] = usable ∧ valid[t][j] ∧ valid(O[t]);  masked entries are 0.
 * 4. ROOT (global motion of the same origin, separate channel):
 *      A_t = O[t] + τ[t]                  valid ⇔ usable ∧ valid(O[t]) ∧ valid(τ[t])
 *      if #valid A ≥ MIN_ROOT_SAMPLES:  Ā = (Σ_valid A_t) / n,  root[t] = R(A_t − Ā) / scale
 *      rootMask[t] = validity above; masked entries are 0.
 * All arithmetic is float64; values are cast to float32 only when written into tensors.
 */
import type { Vec3 } from "@/math/types";
import { BODY_JOINT_INDEX, CANONICAL_BODY_JOINT_COUNT } from "../canonical/canonicalBodySpec";
import type { CanonicalBodyFrame } from "../canonical/types";
import { BODY_NORMALIZATION } from "../constants";
import { add3, div3, median, norm3, rotateYaw, sub3 } from "./numeric";

export type BodyNormalizationReason = "ok" | "empty" | "insufficientScaleSamples";

export type BodyNormalization = {
  usable: boolean;
  reason: BodyNormalizationReason;
  /** Median 3D shoulder width (m); 0 when unusable. */
  scale: number;
  scaleSampleCount: number;
  yawEstimated: boolean;
  yawCos: number;
  yawSin: number;
  /** atan2(yawSin, yawCos) — metadata only. */
  yawRad: number;
  /** shoulderCenter per timestep in the source frame (null = invalid); used for the body-relative wrist. */
  origins: (Vec3 | null)[];
};

export type BodyWindowArrays = {
  normalization: BodyNormalization;
  T: number;
  /** [T, 15, 3] */
  positions: Float32Array;
  /** [T, 15] (1 = valid) */
  mask: Float32Array;
  /** [T, 3] */
  root: Float32Array;
  /** [T] */
  rootMask: Float32Array;
};

const { leftShoulder: LS, rightShoulder: RS, shoulderCenter: SC } = BODY_JOINT_INDEX;

export function computeBodyNormalization(frames: readonly CanonicalBodyFrame[]): BodyNormalization {
  const C = BODY_NORMALIZATION;
  const T = frames.length;
  const origins = frames.map((f) => (f.joints[SC].valid ? f.joints[SC].position : null));
  const widths: number[] = [];
  let S: Vec3 = { x: 0, y: 0, z: 0 };
  for (const f of frames) {
    const l = f.joints[LS];
    const r = f.joints[RS];
    if (!l.valid || !r.valid) continue;
    const d = sub3(l.position, r.position);
    const w = norm3(d);
    if (!(w >= C.MIN_SHOULDER_WIDTH_M && w <= C.MAX_SHOULDER_WIDTH_M)) continue;
    widths.push(w);
    S = add3(S, d);
  }
  const unusable = (reason: BodyNormalizationReason): BodyNormalization => ({
    usable: false,
    reason,
    scale: 0,
    scaleSampleCount: widths.length,
    yawEstimated: false,
    yawCos: 1,
    yawSin: 0,
    yawRad: 0,
    origins,
  });
  if (T === 0) return unusable("empty");
  if (widths.length === 0 || widths.length < Math.ceil(C.MIN_SCALE_SAMPLE_FRACTION * T)) {
    return unusable("insufficientScaleSamples");
  }
  const scale = median(widths);
  const h = Math.sqrt(S.x * S.x + S.z * S.z);
  const yawEstimated = h >= C.MIN_YAW_HORIZONTAL_RATIO * widths.length * scale;
  const yawCos = yawEstimated ? S.x / h : 1;
  const yawSin = yawEstimated ? S.z / h : 0;
  return {
    usable: true,
    reason: "ok",
    scale,
    scaleSampleCount: widths.length,
    yawEstimated,
    yawCos,
    yawSin,
    yawRad: Math.atan2(yawSin, yawCos),
    origins,
  };
}

/** Maps a source-frame point into the window's normalized body frame: R(p − origin) / scale. */
export const toBodyFrame = (p: Vec3, origin: Vec3, n: BodyNormalization): Vec3 =>
  div3(rotateYaw(sub3(p, origin), n.yawCos, n.yawSin), n.scale);

export function normalizeBodyWindow(frames: readonly CanonicalBodyFrame[]): BodyWindowArrays {
  const T = frames.length;
  const J = CANONICAL_BODY_JOINT_COUNT;
  const n = computeBodyNormalization(frames);
  const positions = new Float32Array(T * J * 3);
  const mask = new Float32Array(T * J);
  const root = new Float32Array(T * 3);
  const rootMask = new Float32Array(T);
  if (!n.usable) return { normalization: n, T, positions, mask, root, rootMask };

  for (let t = 0; t < T; t++) {
    const o = n.origins[t];
    if (!o) continue;
    const joints = frames[t].joints;
    for (let j = 0; j < J; j++) {
      if (!joints[j].valid) continue;
      const p = toBodyFrame(joints[j].position, o, n);
      const k = (t * J + j) * 3;
      positions[k] = p.x;
      positions[k + 1] = p.y;
      positions[k + 2] = p.z;
      mask[t * J + j] = 1;
    }
  }

  const absolute: (Vec3 | null)[] = frames.map((f, t) => {
    const o = n.origins[t];
    return o && f.translation.valid ? add3(o, f.translation.position) : null;
  });
  let count = 0;
  let sum: Vec3 = { x: 0, y: 0, z: 0 };
  for (const a of absolute) {
    if (!a) continue;
    sum = add3(sum, a);
    count++;
  }
  if (count >= BODY_NORMALIZATION.MIN_ROOT_SAMPLES) {
    const mean = div3(sum, count);
    absolute.forEach((a, t) => {
      if (!a) return;
      const r = toBodyFrame(a, mean, n);
      root[t * 3] = r.x;
      root[t * 3 + 1] = r.y;
      root[t * 3 + 2] = r.z;
      rootMask[t] = 1;
    });
  }
  return { normalization: n, T, positions, mask, root, rootMask };
}
