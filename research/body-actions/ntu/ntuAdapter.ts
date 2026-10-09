/**
 * NTUAdapter: selected NTU body → CanonicalBodyFrame (BODY_SCHEMA_VERSION 1).
 * Contract: research/body-actions/docs/ntu-adapter-v1.md. Source-specific policy lives here and nowhere else.
 *
 *  - Axes: Kinect camera space (+X sensor's left = performer's right when facing it, +Y up,
 *    +Z away) → canonical (+X performer's left, +Y up, +Z toward the camera) = (−x, y, −z),
 *    a proper rotation (180° about Y). Meters preserved. NO camera-tilt correction (V1).
 *  - Origin: the camera. Joint positions stay camera-relative; translation = (0,0,0), valid.
 *  - 25 → 15: same-named joints (Wrist is WRIST, never Hand); pelvis / shoulderCenter are
 *    hip / shoulder midpoints (as the runtime adapter), NOT SpineBase / SpineShoulder;
 *    head = Kinect Head.
 *  - Joint validity: Tracked → valid (confidence 1); Inferred → valid (0.75); NotTracked →
 *    invalid (0). A stored position that is not physically possible (non-finite, z ≤ 0,
 *    i.e. NTU's (0,0,0) placeholder) → invalid whatever the tracking state.
 *  - Body record with trackingState 0 → the frame is missing (no canonical body).
 *  - Timestamps: frameIndex · 1000 / 30 ms (the files carry none), which lands exactly on
 *    the canonical 30 Hz grid. Missing frames stay missing; nothing is interpolated.
 */
import type { Vec3 } from "@/math/types";
import { CANONICAL_BODY_JOINTS, type CanonicalBodyJoint } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame, CanonicalPoint } from "@/perception/canonical/types";
import { isNtuBodyRecordTracked, isNtuPositionUsable } from "./ntuBodyTracks";
import { selectNtuPerformer, type NtuPerformerSelection, type NtuSelectionStatus } from "./ntuBodySelection";
import { NTU_JOINT, NTU_NOMINAL_FRAME_RATE_HZ, NTU_TRACKING_STATE, type NtuJointName } from "./ntuJoints";
import type { NtuBody, NtuJoint, NtuSequence, NtuSequenceMeta } from "./ntuTypes";

/**
 * `confidence` of canonical points from NTU. Metadata only: Preprocessing V1 reads `valid`
 * exclusively (and the resampler merely interpolates confidence). Values keep Tracked and
 * Inferred distinguishable, and Inferred sits strictly above RUNTIME_BODY_MIN_VISIBILITY
 * (0.5, inclusive) so a consumer re-applying the runtime reliability rule agrees with valid.
 */
export const NTU_JOINT_CONFIDENCE = { tracked: 1, inferred: 0.75 } as const;

/** Kinect camera space → canonical axes. The ONLY place the sign flips happen. `0 − v` avoids −0. */
export function ntuToCanonicalPosition(p: { x: number; y: number; z: number }): Vec3 {
  return { x: 0 - p.x, y: p.y, z: 0 - p.z };
}

export function ntuFrameTimestampMs(frameIndex: number): number {
  return (frameIndex * 1000) / NTU_NOMINAL_FRAME_RATE_HZ;
}

export type NtuCanonicalSource =
  | { kind: "joint"; source: NtuJointName }
  | { kind: "midpoint"; sources: readonly [NtuJointName, NtuJointName] };

/** Exact 25 → 15 mapping (matches NTU_KINECT_V2_SOURCE_JOINTS in canonicalBodySpec.ts). */
export const NTU_TO_CANONICAL: Readonly<Record<CanonicalBodyJoint, NtuCanonicalSource>> = Object.freeze({
  pelvis: { kind: "midpoint", sources: ["HipLeft", "HipRight"] },
  shoulderCenter: { kind: "midpoint", sources: ["ShoulderLeft", "ShoulderRight"] },
  head: { kind: "joint", source: "Head" },
  leftShoulder: { kind: "joint", source: "ShoulderLeft" },
  leftElbow: { kind: "joint", source: "ElbowLeft" },
  leftWrist: { kind: "joint", source: "WristLeft" },
  rightShoulder: { kind: "joint", source: "ShoulderRight" },
  rightElbow: { kind: "joint", source: "ElbowRight" },
  rightWrist: { kind: "joint", source: "WristRight" },
  leftHip: { kind: "joint", source: "HipLeft" },
  leftKnee: { kind: "joint", source: "KneeLeft" },
  leftAnkle: { kind: "joint", source: "AnkleLeft" },
  rightHip: { kind: "joint", source: "HipRight" },
  rightKnee: { kind: "joint", source: "KneeRight" },
  rightAnkle: { kind: "joint", source: "AnkleRight" },
});

/** Distinct NTU joints the mapping reads (13 of 25). */
export const NTU_JOINTS_USED: readonly NtuJointName[] = Object.freeze([
  ...new Set(Object.values(NTU_TO_CANONICAL).flatMap((s) => (s.kind === "joint" ? [s.source] : [...s.sources]))),
]);

export type NtuJointInterpretation = "tracked" | "inferred" | "notTracked" | "invalidPosition";

const ZERO = (): Vec3 => ({ x: 0, y: 0, z: 0 });
const invalidPoint = (): CanonicalPoint => ({ position: ZERO(), confidence: 0, valid: false });

export function interpretNtuJoint(j: NtuJoint): { point: CanonicalPoint; kind: NtuJointInterpretation } {
  if (j.trackingState === NTU_TRACKING_STATE.notTracked) return { point: invalidPoint(), kind: "notTracked" };
  if (!isNtuPositionUsable(j)) return { point: invalidPoint(), kind: "invalidPosition" };
  const tracked = j.trackingState === NTU_TRACKING_STATE.tracked;
  return {
    point: {
      position: ntuToCanonicalPosition(j),
      confidence: tracked ? NTU_JOINT_CONFIDENCE.tracked : NTU_JOINT_CONFIDENCE.inferred,
      valid: true,
    },
    kind: tracked ? "tracked" : "inferred",
  };
}

/** (a + b) / 2, valid iff both valid, confidence = min — identical to the runtime adapter's rule. */
function midpoint(a: CanonicalPoint, b: CanonicalPoint): CanonicalPoint {
  if (!a.valid || !b.valid) return { ...invalidPoint(), confidence: Math.min(a.confidence, b.confidence) };
  return {
    position: {
      x: (a.position.x + b.position.x) / 2,
      y: (a.position.y + b.position.y) / 2,
      z: (a.position.z + b.position.z) / 2,
    },
    confidence: Math.min(a.confidence, b.confidence),
    valid: true,
  };
}

export type NtuJointCounts = Record<NtuJointInterpretation, number>;

export type NtuBodyConversion =
  | { ok: true; frame: CanonicalBodyFrame; jointCounts: NtuJointCounts }
  | { ok: false; reason: "bodyNotTracked" };

/** One NTU body record → canonical frame (or an explicit rejection; never a skeleton of zeros). */
export function canonicalBodyFromNtuBody(body: NtuBody, frameIndex: number, sequenceId: string): NtuBodyConversion {
  if (!isNtuBodyRecordTracked(body)) return { ok: false, reason: "bodyNotTracked" };
  const jointCounts: NtuJointCounts = { tracked: 0, inferred: 0, notTracked: 0, invalidPosition: 0 };
  const source = new Map<NtuJointName, CanonicalPoint>();
  for (const name of NTU_JOINTS_USED) {
    const { point, kind } = interpretNtuJoint(body.joints[NTU_JOINT[name]]);
    source.set(name, point);
    jointCounts[kind]++;
  }
  const joints = CANONICAL_BODY_JOINTS.map((name) => {
    const s = NTU_TO_CANONICAL[name];
    return s.kind === "joint" ? { ...source.get(s.source)! } : midpoint(source.get(s.sources[0])!, source.get(s.sources[1])!);
  });
  return {
    ok: true,
    frame: {
      timestampMs: ntuFrameTimestampMs(frameIndex),
      sequenceId,
      joints,
      translation: { position: ZERO(), confidence: 1, valid: true }, // origin = camera
      rejectedReason: null,
    },
    jointCounts,
  };
}

export type NtuFrameRejection = "noBody" | "selectedBodyAbsent" | "bodyNotTracked";

export type NtuAdaptedFrame = {
  frameIndex: number;
  timestampMs: number;
  /** Selected Kinect bodyId when its record is present in this frame. */
  sourceBodyId: string | null;
  /** null ⇔ missing observation (see rejectionReason). */
  body: CanonicalBodyFrame | null;
  rejectionReason: NtuFrameRejection | null;
  diagnostics: { bodiesInFrame: number; jointCounts: NtuJointCounts | null };
};

export type NtuAdaptedSequence = {
  meta: NtuSequenceMeta;
  /** = meta.name; the canonical `sequenceId` (continuity scope). */
  sequenceId: string;
  status: NtuSelectionStatus;
  selection: NtuPerformerSelection;
  /** One entry per SOURCE frame (original indices) when a performer was selected; empty otherwise. */
  frames: NtuAdaptedFrame[];
};

export function adaptNtuSequence(seq: NtuSequence, selection: NtuPerformerSelection = selectNtuPerformer(seq)): NtuAdaptedSequence {
  const sequenceId = seq.meta.name;
  const base = { meta: seq.meta, sequenceId, status: selection.status, selection };
  if (selection.status !== "selected" || selection.bodyId === null) return { ...base, frames: [] };
  const id = selection.bodyId;
  const frames = seq.frames.map((f): NtuAdaptedFrame => {
    const common = { frameIndex: f.frameIndex, timestampMs: ntuFrameTimestampMs(f.frameIndex) };
    const bodiesInFrame = f.bodies.length;
    const record = f.bodies.find((b) => b.bodyId === id);
    if (!record) {
      const reason: NtuFrameRejection = bodiesInFrame ? "selectedBodyAbsent" : "noBody";
      return { ...common, sourceBodyId: null, body: null, rejectionReason: reason, diagnostics: { bodiesInFrame, jointCounts: null } };
    }
    const c = canonicalBodyFromNtuBody(record, f.frameIndex, sequenceId);
    return c.ok
      ? { ...common, sourceBodyId: id, body: c.frame, rejectionReason: null, diagnostics: { bodiesInFrame, jointCounts: c.jointCounts } }
      : { ...common, sourceBodyId: id, body: null, rejectionReason: c.reason, diagnostics: { bodiesInFrame, jointCounts: null } };
  });
  return { ...base, frames };
}

/**
 * The adapted sequence as the CanonicalBodyFrame list Preprocessing V1 consumes: one frame
 * per source frame, missing frames as explicit all-invalid frames (like the runtime adapter's
 * "noBody"). Keeping them preserves the sequence anchor (frame 0) and hence the grid
 * alignment; being invalid, they are never interpolated from or read.
 */
export function ntuCanonicalBodyFrames(adapted: NtuAdaptedSequence): CanonicalBodyFrame[] {
  return adapted.frames.map(
    (f) =>
      f.body ?? {
        timestampMs: f.timestampMs,
        sequenceId: adapted.sequenceId,
        joints: CANONICAL_BODY_JOINTS.map(invalidPoint),
        translation: invalidPoint(),
        rejectedReason: f.rejectionReason,
      },
  );
}
