/** Synthetic, source-neutral canonical data for ML-foundation tests and parity fixtures. */
import type { Vec3 } from "@/math/types";
import { CANONICAL_BODY_JOINTS, type CanonicalBodyJoint } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame, CanonicalHandFrame, CanonicalPoint, CanonicalSide } from "@/perception/canonical/types";

export const FRAME_MS = 1000 / 30;

/** Standing person, canonical axes, pelvis origin, meters (shoulder width 0.36 m). */
export const STANDING: Readonly<Record<CanonicalBodyJoint, Vec3>> = Object.freeze({
  pelvis: { x: 0, y: 0, z: 0 },
  shoulderCenter: { x: 0, y: 0.5, z: 0 },
  head: { x: 0, y: 0.68, z: 0.02 },
  leftShoulder: { x: 0.18, y: 0.5, z: 0 },
  leftElbow: { x: 0.22, y: 0.22, z: 0 },
  leftWrist: { x: 0.24, y: -0.03, z: 0.02 },
  rightShoulder: { x: -0.18, y: 0.5, z: 0 },
  rightElbow: { x: -0.22, y: 0.22, z: 0 },
  rightWrist: { x: -0.24, y: -0.03, z: 0.02 },
  leftHip: { x: 0.09, y: 0, z: 0 },
  leftKnee: { x: 0.1, y: -0.43, z: 0.01 },
  leftAnkle: { x: 0.1, y: -0.85, z: -0.01 },
  rightHip: { x: -0.09, y: 0, z: 0 },
  rightKnee: { x: -0.1, y: -0.43, z: 0.01 },
  rightAnkle: { x: -0.1, y: -0.85, z: -0.01 },
});

export type Transform = (p: Vec3) => Vec3;
export const identity: Transform = (p) => ({ ...p });

/** Rotation about +Y by `rad` (x' = c·x + s·z, z' = −s·x + c·z). */
export const yaw = (rad: number): Transform => (p) => ({
  x: Math.cos(rad) * p.x + Math.sin(rad) * p.z,
  y: p.y,
  z: -Math.sin(rad) * p.x + Math.cos(rad) * p.z,
});
/** Rotation about +X by `rad` (positive tilts +Y toward +Z: a forward bow for a person facing +Z). */
export const pitch = (rad: number): Transform => (p) => ({
  x: p.x,
  y: Math.cos(rad) * p.y - Math.sin(rad) * p.z,
  z: Math.sin(rad) * p.y + Math.cos(rad) * p.z,
});
/** Rotation about +Z by `rad`. */
export const roll = (rad: number): Transform => (p) => ({
  x: Math.cos(rad) * p.x - Math.sin(rad) * p.y,
  y: Math.sin(rad) * p.x + Math.cos(rad) * p.y,
  z: p.z,
});
export const scaleBy = (k: number): Transform => (p) => ({ x: p.x * k, y: p.y * k, z: p.z * k });
export const translateBy = (o: Vec3): Transform => (p) => ({ x: p.x + o.x, y: p.y + o.y, z: p.z + o.z });
export const compose = (...ts: Transform[]): Transform => (p) => ts.reduce((q, t) => t(q), p);

export type BodyOpts = {
  sequenceId?: string;
  pose?: Partial<Record<CanonicalBodyJoint, Vec3>>;
  invalid?: CanonicalBodyJoint[];
  /** Applied to every joint (pose space). */
  transform?: Transform;
  /** Absolute position of the frame origin (camera-fixed); null = invalid translation. */
  translation?: Vec3 | null;
  confidence?: number;
};

const point = (position: Vec3, valid: boolean, confidence = 1): CanonicalPoint => ({ position, confidence: valid ? confidence : 0, valid });

export function bodyFrame(timestampMs: number, o: BodyOpts = {}): CanonicalBodyFrame {
  const t = o.transform ?? identity;
  const invalid = new Set(o.invalid ?? []);
  return {
    timestampMs,
    sequenceId: o.sequenceId ?? "seq",
    joints: CANONICAL_BODY_JOINTS.map((name) =>
      point(t(o.pose?.[name] ?? STANDING[name]), !invalid.has(name), o.confidence ?? 1),
    ),
    translation: o.translation === null ? point({ x: 0, y: 0, z: 0 }, false) : point(o.translation ?? { x: 0, y: 0.9, z: -2.5 }, true),
    rejectedReason: null,
  };
}

/** n frames at exact 30 Hz starting at `t0`. */
export const bodyFrames = (n: number, t0 = 0, o: BodyOpts | ((i: number) => BodyOpts) = {}) =>
  Array.from({ length: n }, (_, i) => bodyFrame(t0 + (i * 1000) / 30, typeof o === "function" ? o(i) : o));

// ---------------------------------------------------------------------------
// Hands

/**
 * RIGHT hand in its own palm frame (x → index side, y → fingers, z → out of the palm),
 * wrist at origin, meters. `curl` bends the four fingers toward +z (into the palm side),
 * `thumbCurl` folds the thumb.
 */
export function rightHandLocal(curl = 0, thumbCurl = 0): Vec3[] {
  const mcps: Vec3[] = [
    { x: 0.025, y: 0.085, z: 0 }, // index
    { x: 0.003, y: 0.09, z: 0 }, // middle
    { x: -0.017, y: 0.085, z: 0 }, // ring
    { x: -0.035, y: 0.075, z: 0 }, // pinky
  ];
  const segs = [0.045, 0.028, 0.024];
  const fingers = mcps.map((mcp) => {
    const pts = [mcp];
    let a = 0;
    for (const len of segs) {
      a += curl;
      const prev = pts[pts.length - 1];
      pts.push({ x: prev.x, y: prev.y + Math.cos(a) * len, z: prev.z + Math.sin(a) * len });
    }
    return pts;
  });
  const cmc = { x: 0.02, y: 0.025, z: 0.01 };
  const thumb = [cmc];
  let dir = { x: 0.7, y: 0.65, z: 0.3 };
  for (const len of [0.035, 0.032, 0.027]) {
    dir = { x: dir.x * Math.cos(thumbCurl) - 0.3 * Math.sin(thumbCurl), y: dir.y, z: dir.z + Math.sin(thumbCurl) * 0.6 };
    const n = Math.hypot(dir.x, dir.y, dir.z);
    const prev = thumb[thumb.length - 1];
    thumb.push({ x: prev.x + (dir.x / n) * len, y: prev.y + (dir.y / n) * len, z: prev.z + (dir.z / n) * len });
  }
  return [{ x: 0, y: 0, z: 0 }, ...thumb, ...fingers.flat()];
}

export const mirrorPoint = (p: Vec3): Vec3 => ({ x: -p.x, y: p.y, z: p.z });

export type HandOpts = {
  sequenceId?: string;
  side?: CanonicalSide;
  valid?: boolean;
  placed?: boolean;
  trackId?: number | null;
  joints?: Vec3[] | null;
};

export function handFrame(timestampMs: number, o: HandOpts = {}): CanonicalHandFrame {
  const joints = o.joints === undefined ? rightHandLocal() : o.joints;
  return {
    timestampMs,
    sequenceId: o.sequenceId ?? "seq",
    side: o.side ?? "right",
    valid: joints !== null && (o.valid ?? true),
    joints: joints ? joints.map((p) => ({ ...p })) : null,
    placedInBodyFrame: joints !== null && (o.placed ?? true),
    trackId: o.trackId === undefined ? 1 : o.trackId,
  };
}

/** Right-hand local geometry placed in the world: wrist at `wrist`, then `transform` about the wrist. */
export const placeHand = (local: Vec3[], wrist: Vec3, transform: Transform = identity): Vec3[] =>
  local.map((p) => translateBy(wrist)(transform(p)));

/** Row-major nested view of a flat Float32Array (for readable assertions / fixtures). */
export function nest(data: Float32Array, shape: number[]): unknown {
  if (shape.length === 1) return Array.from(data.subarray(0, shape[0]));
  const inner = shape.slice(1).reduce((a, b) => a * b, 1);
  return Array.from({ length: shape[0] }, (_, i) => nest(data.subarray(i * inner, (i + 1) * inner), shape.slice(1)));
}
