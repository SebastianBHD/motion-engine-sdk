/**
 * Raw NTU RGB+D `.skeleton` content, exactly as stored (source semantics, Kinect camera
 * space, meters). Produced by ntuParser.ts; nothing here is canonical or interpreted.
 */
import type { NtuTrackingState } from "./ntuJoints";

/** Filename metadata `SsssCcccPpppRrrrAaaa` (all 1-based integers as written). */
export type NtuSequenceMeta = {
  /** File stem, e.g. "S001C002P003R002A013" — unique per recording. */
  name: string;
  setup: number;
  camera: number;
  performer: number;
  replication: number;
  action: number;
};

export type NtuJoint = {
  /** Kinect camera space, meters: +X sensor's left, +Y up, +Z away from the sensor. */
  x: number;
  y: number;
  z: number;
  /** 2D projections (depth 512×424 / color 1920×1080 px). NaN is stored literally in some files. Diagnostics only. */
  depthX: number;
  depthY: number;
  colorX: number;
  colorY: number;
  /** Joint orientation quaternion (all zeros for leaf joints). Diagnostics only. */
  orientationW: number;
  orientationX: number;
  orientationY: number;
  orientationZ: number;
  trackingState: NtuTrackingState;
};

export type NtuBody = {
  /** Kinect tracking id. A 64-bit integer: kept as a STRING (as JS numbers, distinct NTU ids collide). */
  bodyId: string;
  /** Bit field: 1 right, 2 left, 4 top, 8 bottom edge of the field of view. */
  clippedEdges: number;
  handLeftConfidence: number;
  handLeftState: number;
  handRightConfidence: number;
  handRightState: number;
  isRestricted: number;
  leanX: number;
  leanY: number;
  /** Body record tracking state (0 = not tracked). */
  trackingState: NtuTrackingState;
  /** Always NTU_JOINT_COUNT joints in NTU_JOINTS order (the parser enforces it). */
  joints: NtuJoint[];
};

export type NtuFrame = {
  /** 0-based position in the file. */
  frameIndex: number;
  /** 0..n bodies, in file order. */
  bodies: NtuBody[];
};

export type NtuSequence = {
  meta: NtuSequenceMeta;
  frames: NtuFrame[];
};
