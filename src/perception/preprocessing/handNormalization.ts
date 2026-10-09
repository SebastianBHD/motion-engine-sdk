/**
 * Hand normalization (PREPROCESSING_VERSION 1). p_i, i = 0…20 in CANONICAL_HAND_JOINTS
 * order (0 = wrist, 5 = indexMcp, 9 = middleMcp, 13 = ringMcp, 17 = pinkyMcp).
 *
 * 1. WRIST CENTRING + CANONICAL HANDEDNESS (right). Reflection BEFORE the palm basis:
 *      d_i = M (p_i − p_0),   M = diag(−1, 1, 1) for a LEFT hand, identity for a right hand
 *    A left hand becomes its exact mirror image, i.e. a right hand; the basis below is
 *    then built with one right-handed recipe for every hand (a proper rotation, det +1).
 * 2. PALM SCALE:  s = (|d_5| + |d_9| + |d_13| + |d_17|) / 4          (require s ≥ MIN_PALM_SCALE)
 * 3. PALM BASIS (orthonormal, right-handed):
 *      y_h = d_9 / |d_9|                         wrist → middle MCP   (require |d_9| ≥ MIN_LONG_AXIS_RATIO·s)
 *      a   = d_5 − d_17                          pinky MCP → index MCP
 *      a⊥  = a − (a·y_h) y_h                     (require |a⊥| ≥ MIN_SPREAD_RATIO·s)
 *      x_h = a⊥ / |a⊥|
 *      z_h = x_h × y_h                           = palm normal, pointing OUT of the palm (right hand)
 * 4. LOCAL SHAPE:   l_i = (d_i·x_h, d_i·y_h, d_i·z_h) / s           l_0 = 0, l_9 = (0, |d_9|/s, 0)
 * 5. GLOBAL ORIENTATION, 6D (first two columns of R = [x_h y_h z_h], Zhou et al. 2019):
 *      o = (x_h.x, x_h.y, x_h.z, y_h.x, y_h.y, y_h.z)   in camera-aligned canonical axes
 *    (mirrored for left hands). z_h = x_h × y_h is recoverable. Not yaw-normalized, so it
 *    exists without a body. Local shape alone cannot tell a hand from the same hand turned
 *    upside down; the orientation can.
 * 6. BODY-RELATIVE WRIST (temporal windows only), with the BODY window's normalization:
 *      wrist[t] = M · R(p_0 − O[t]) / scale      (reflection AFTER the yaw rotation, i.e.
 *    across the body's sagittal plane, so left and right placements are symmetric)
 *      wristMask[t] = handMask[t] ∧ placedInBodyFrame ∧ body usable ∧ valid(O[t])
 * Degenerate / non-finite geometry → handMask = 0 and all outputs 0.
 */
import type { Vec3 } from "@/math/types";
import { CANONICAL_HAND_JOINT_COUNT, HAND_JOINT_INDEX } from "../canonical/canonicalHandSpec";
import type { CanonicalHandFrame, CanonicalSide } from "../canonical/types";
import { HAND_NORMALIZATION } from "../constants";
import { type BodyNormalization, toBodyFrame } from "./bodyNormalization";
import { cross3, div3, dot3, isFinite3, mirrorX, norm3, scale3, sub3 } from "./numeric";

export type HandShape = {
  /** 21 wrist-centred, palm-frame, palm-scale-normalized points (canonical right hand). */
  local: Vec3[];
  xAxis: Vec3;
  yAxis: Vec3;
  zAxis: Vec3;
  /** s, in source units (m). */
  palmScale: number;
};

const { wrist: W, indexMcp: I, middleMcp: M, ringMcp: R, pinkyMcp: P } = HAND_JOINT_INDEX;

/** Steps 1–5. Null when the palm frame cannot be built. */
export function canonicalizeHandShape(joints: readonly Vec3[], side: CanonicalSide): HandShape | null {
  const C = HAND_NORMALIZATION;
  if (joints.length !== CANONICAL_HAND_JOINT_COUNT || !joints.every(isFinite3)) return null;
  const w = joints[W];
  const d = joints.map((p) => (side === "left" ? mirrorX(sub3(p, w)) : sub3(p, w)));
  const s = (norm3(d[I]) + norm3(d[M]) + norm3(d[R]) + norm3(d[P])) / 4;
  if (!(s >= C.MIN_PALM_SCALE)) return null;
  const longLen = norm3(d[M]);
  if (!(longLen >= C.MIN_LONG_AXIS_RATIO * s)) return null;
  const y = div3(d[M], longLen);
  const a = sub3(d[I], d[P]);
  const aPerp = sub3(a, scale3(y, dot3(a, y)));
  const spread = norm3(aPerp);
  if (!(spread >= C.MIN_SPREAD_RATIO * s)) return null;
  const x = div3(aPerp, spread);
  const z = cross3(x, y);
  const local = d.map((v) => ({ x: dot3(v, x) / s, y: dot3(v, y) / s, z: dot3(v, z) / s }));
  return { local, xAxis: x, yAxis: y, zAxis: z, palmScale: s };
}

export type HandFrameArrays = {
  /** [21, 3] */
  local: Float32Array;
  /** [6] */
  orientation: Float32Array;
  /** [1] */
  handMask: Float32Array;
  palmScale: number;
};

function writeShape(shape: HandShape, local: Float32Array, lo: number, orientation: Float32Array, oo: number) {
  shape.local.forEach((v, i) => {
    local[lo + i * 3] = v.x;
    local[lo + i * 3 + 1] = v.y;
    local[lo + i * 3 + 2] = v.z;
  });
  const { xAxis: x, yAxis: y } = shape;
  orientation.set([x.x, x.y, x.z, y.x, y.y, y.z], oo);
}

/** Static (single-timestep) hand input. */
export function normalizeHandFrame(frame: CanonicalHandFrame): HandFrameArrays {
  const local = new Float32Array(CANONICAL_HAND_JOINT_COUNT * 3);
  const orientation = new Float32Array(6);
  const handMask = new Float32Array(1);
  const shape = frame.valid && frame.joints ? canonicalizeHandShape(frame.joints, frame.side) : null;
  if (!shape) return { local, orientation, handMask, palmScale: 0 };
  writeShape(shape, local, 0, orientation, 0);
  handMask[0] = 1;
  return { local, orientation, handMask, palmScale: shape.palmScale };
}

export type HandWindowArrays = {
  T: number;
  /** [T, 21, 3] */
  local: Float32Array;
  /** [T, 6] */
  orientation: Float32Array;
  /** [T] */
  handMask: Float32Array;
  /** [T, 3] */
  wrist: Float32Array;
  /** [T] */
  wristMask: Float32Array;
  /** Per timestep palm scale (0 where masked). Metadata. */
  palmScale: number[];
};

/**
 * Temporal hand input from T resampled frames of one side. `body` is the normalization
 * of the BODY window over the same grid timesteps (null → wristMask all 0).
 */
export function normalizeHandWindow(frames: readonly CanonicalHandFrame[], body: BodyNormalization | null): HandWindowArrays {
  const T = frames.length;
  const J = CANONICAL_HAND_JOINT_COUNT;
  if (body && body.origins.length !== T) throw new Error("normalizeHandWindow: body window length mismatch");
  const out: HandWindowArrays = {
    T,
    local: new Float32Array(T * J * 3),
    orientation: new Float32Array(T * 6),
    handMask: new Float32Array(T),
    wrist: new Float32Array(T * 3),
    wristMask: new Float32Array(T),
    palmScale: new Array<number>(T).fill(0),
  };
  frames.forEach((f, t) => {
    const shape = f.valid && f.joints ? canonicalizeHandShape(f.joints, f.side) : null;
    if (!shape) return;
    writeShape(shape, out.local, t * J * 3, out.orientation, t * 6);
    out.handMask[t] = 1;
    out.palmScale[t] = shape.palmScale;
    const origin = body?.usable ? body.origins[t] : null;
    if (!origin || !f.placedInBodyFrame) return;
    const r = toBodyFrame(f.joints![W], origin, body!);
    const v = f.side === "left" ? mirrorX(r) : r;
    out.wrist.set([v.x, v.y, v.z], t * 3);
    out.wristMask[t] = 1;
  });
  return out;
}
