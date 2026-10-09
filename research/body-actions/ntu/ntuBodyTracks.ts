/**
 * Body TRACKS of one NTU recording: all records sharing a Kinect bodyId, with
 * action-agnostic geometric features used by the performer selector. Source camera
 * space, meters. No canonical conversion happens here.
 */
import { NTU_JOINT, NTU_TRACKING_STATE } from "./ntuJoints";
import type { NtuBody, NtuJoint, NtuSequence } from "./ntuTypes";

/**
 * The stored 3D position is physically possible for a Kinect v2 observation: finite, and
 * in front of the sensor (z > 0). This excludes the exact (0, 0, 0) that NTU stores for
 * joints it has no position for (z = 0 is the sensor itself; 0 real joints have z ≤ 0).
 */
export function isNtuPositionUsable(j: NtuJoint): boolean {
  return Number.isFinite(j.x) && Number.isFinite(j.y) && Number.isFinite(j.z) && j.z > 0;
}

/** A joint position the source measured or inferred: not NotTracked and a usable position. */
export function isNtuJointObserved(j: NtuJoint): boolean {
  return j.trackingState !== NTU_TRACKING_STATE.notTracked && isNtuPositionUsable(j);
}

/** Body record usable at all: the body itself is tracked. */
export const isNtuBodyRecordTracked = (b: NtuBody): boolean => b.trackingState !== NTU_TRACKING_STATE.notTracked;

export type NtuTrackRecord = { frameIndex: number; body: NtuBody };

export type NtuBodyTrack = {
  bodyId: string;
  /** Records in frame order (one per frame the id appears in). */
  records: NtuTrackRecord[];
};

export type NtuTrackFeatures = {
  bodyId: string;
  firstFrame: number;
  lastFrame: number;
  /** Frames the id appears in. */
  frames: number;
  /** Frames whose body record is tracked (trackingState ≠ 0). */
  trackedRecords: number;
  /** Fraction of joints (over tracked records) with trackingState Tracked. */
  trackedJointFraction: number;
  /** Medians over tracked records (NaN when not measurable). */
  observedJoints: number;
  /** Vertical extent of the observed joints (max y − min y). */
  height: number;
  /** Horizontal extent in camera X. */
  width: number;
  /** |SpineShoulder − SpineBase|. */
  torso: number;
  /** |ShoulderLeft − ShoulderRight|. */
  shoulderWidth: number;
  /** SpineBase depth (camera z). */
  depth: number;
  /** Fraction of tracked records with Head above SpineBase (camera +Y). */
  uprightFraction: number;
  /** Median over consecutive records of the mean per-joint displacement (m/frame). */
  motion: number;
};

export function buildNtuBodyTracks(seq: NtuSequence): NtuBodyTrack[] {
  const tracks = new Map<string, NtuBodyTrack>();
  for (const frame of seq.frames) {
    for (const body of frame.bodies) {
      let t = tracks.get(body.bodyId);
      if (!t) tracks.set(body.bodyId, (t = { bodyId: body.bodyId, records: [] }));
      t.records.push({ frameIndex: frame.frameIndex, body });
    }
  }
  return [...tracks.values()];
}

function median(values: number[]): number {
  if (!values.length) return Number.NaN;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function dist(a: NtuJoint, b: NtuJoint): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function ntuTrackFeatures(track: NtuBodyTrack): NtuTrackFeatures {
  const usable = track.records.filter((r) => isNtuBodyRecordTracked(r.body));
  const observed: number[] = [];
  const height: number[] = [];
  const width: number[] = [];
  const torso: number[] = [];
  const shoulders: number[] = [];
  const depth: number[] = [];
  const motion: number[] = [];
  let tracked = 0;
  let upright = 0;
  let uprightN = 0;
  let prev: NtuBody | null = null;
  for (const { body } of usable) {
    const J = body.joints;
    const obs = J.filter(isNtuJointObserved);
    tracked += J.filter((j) => j.trackingState === NTU_TRACKING_STATE.tracked).length;
    observed.push(obs.length);
    if (obs.length >= 2) {
      height.push(Math.max(...obs.map((j) => j.y)) - Math.min(...obs.map((j) => j.y)));
      width.push(Math.max(...obs.map((j) => j.x)) - Math.min(...obs.map((j) => j.x)));
    }
    const base = J[NTU_JOINT.SpineBase];
    const top = J[NTU_JOINT.SpineShoulder];
    const head = J[NTU_JOINT.Head];
    const sl = J[NTU_JOINT.ShoulderLeft];
    const sr = J[NTU_JOINT.ShoulderRight];
    if (isNtuJointObserved(base) && isNtuJointObserved(top)) torso.push(dist(base, top));
    if (isNtuJointObserved(sl) && isNtuJointObserved(sr)) shoulders.push(dist(sl, sr));
    if (isNtuJointObserved(base)) depth.push(base.z);
    if (isNtuJointObserved(head) && isNtuJointObserved(base)) {
      uprightN++;
      if (head.y > base.y) upright++;
    }
    if (prev) {
      let sum = 0;
      let n = 0;
      for (let j = 0; j < J.length; j++) {
        if (isNtuJointObserved(J[j]) && isNtuJointObserved(prev.joints[j])) {
          sum += dist(J[j], prev.joints[j]);
          n++;
        }
      }
      if (n) motion.push(sum / n);
    }
    prev = body;
  }
  const recs = track.records;
  return {
    bodyId: track.bodyId,
    firstFrame: recs[0].frameIndex,
    lastFrame: recs[recs.length - 1].frameIndex,
    frames: recs.length,
    trackedRecords: usable.length,
    trackedJointFraction: usable.length ? tracked / (usable.length * 25) : 0,
    observedJoints: median(observed),
    height: median(height),
    width: median(width),
    torso: median(torso),
    shoulderWidth: median(shoulders),
    depth: median(depth),
    uprightFraction: uprightN ? upright / uprightN : Number.NaN,
    motion: median(motion),
  };
}
