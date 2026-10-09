/**
 * MotionObservation stream → stable MotionFrame stream.
 *
 * Two explicit concerns, kept separate:
 *  1. Temporal filtering — One Euro per joint (hands filtered in wrist-local
 *     space so fingers do not lag behind or drift from the arm).
 *  2. Continuity under tracking loss — hold the last stable pose for a short
 *     window, then fade confidences to 0 (consumers ease toward neutral), and
 *     expose TRACKING / PARTIAL / LOST.
 *
 * Deterministic: output depends only on the input sequence and timestamps.
 * Never emits NaN/Infinity: non-finite input is rejected and the last value held.
 */
import type { Vec3 } from "@/math/types";
import { add, isFiniteVec3, sub } from "@/math/vec3";
import { clamp01 } from "@/math/scalar";
import {
  BODY_JOINT_NAMES,
  MOTION_FRAME_SCHEMA_VERSION,
  type BodyJointName,
  type BodyPose,
  type HandObservation,
  type HandPose,
  type HandSide,
  type Joint,
  type MotionFrame,
  type RootMotion,
  type TrackingState,
} from "../types";
import type { MotionObservation } from "../normalization/MotionNormalizer";
import { createNeutralBodyPose } from "../neutral";
import { handJointList, HAND_JOINT_COUNT, mapHandJoints } from "../topology";
import { OneEuroFilterVec3, type OneEuroParams } from "./OneEuroFilter";

export type SmoothingParams = OneEuroParams;

export type ContinuityParams = {
  /** Keep the last pose unchanged for this long after an observation is missing. */
  holdMs: number;
  /** Then fade its confidence to 0 over this duration. */
  fadeMs: number;
  /** Joints below this confidence do not update their filtered position. */
  minJointConfidence: number;
  /** Body confidence needed for state TRACKING (otherwise PARTIAL). */
  trackingConfidence: number;
};

export const DEFAULT_CONTINUITY: ContinuityParams = {
  holdMs: 250,
  fadeMs: 1000,
  minJointConfidence: 0.15,
  trackingConfidence: 0.6,
};

/**
 * Maps one user-facing "smoothing amount" ∈ [0, 1] to One Euro parameters.
 * 0 → almost raw, 1 → very smooth. Units: positions in meters.
 */
export function smoothingParamsFromAmount(amount: number, responsiveness = 0.5): SmoothingParams {
  const a = clamp01(amount);
  const r = clamp01(responsiveness);
  return {
    minCutoff: 8 * Math.pow(0.3 / 8, a), // 8 Hz … 0.3 Hz, geometric
    beta: 0.5 + r * 9.5, // 0.5 … 10 per (m/s)
    dCutoff: 1.0,
  };
}

const CORE_BODY_JOINTS: BodyJointName[] = ["leftShoulder", "rightShoulder", "leftHip", "rightHip"];

type HandTrack = {
  filters: OneEuroFilterVec3[];
  last: HandPose | null;
  lastSeen: number;
  /** Tracker track id of the held hand (null if the source provides none). */
  trackId: number | null;
  /** Smoothed body-space position of the hand's wrist (its anchor). */
  anchorFilter: OneEuroFilterVec3;
  anchor: Vec3 | null;
};

export class MotionSmoother {
  private smoothing: SmoothingParams;
  private continuity: ContinuityParams;

  private bodyFilters = new Map<BodyJointName, OneEuroFilterVec3>();
  private rootFilter: OneEuroFilterVec3;
  private lastBody: BodyPose | null = null;
  private lastRoot: RootMotion | null = null;
  private bodyLastSeen = -Infinity;
  private hands: Record<HandSide, HandTrack>;

  constructor(smoothing: SmoothingParams = smoothingParamsFromAmount(0.5), continuity: Partial<ContinuityParams> = {}) {
    this.smoothing = smoothing;
    this.continuity = { ...DEFAULT_CONTINUITY, ...continuity };
    for (const name of BODY_JOINT_NAMES) this.bodyFilters.set(name, new OneEuroFilterVec3(smoothing));
    this.rootFilter = new OneEuroFilterVec3(smoothing);
    const handTrack = (): HandTrack => ({
      filters: Array.from({ length: HAND_JOINT_COUNT }, () => new OneEuroFilterVec3(smoothing)),
      last: null,
      lastSeen: -Infinity,
      trackId: null,
      anchorFilter: new OneEuroFilterVec3(smoothing),
      anchor: null,
    });
    this.hands = { left: handTrack(), right: handTrack() };
  }

  setSmoothing(params: SmoothingParams): void {
    this.smoothing = params;
    for (const f of this.bodyFilters.values()) f.setParams(params);
    this.rootFilter.setParams(params);
    for (const side of ["left", "right"] as const) {
      for (const f of this.hands[side].filters) f.setParams(params);
      this.hands[side].anchorFilter.setParams(params);
    }
  }

  setContinuity(params: Partial<ContinuityParams>): void {
    this.continuity = { ...this.continuity, ...params };
  }

  reset(): void {
    for (const f of this.bodyFilters.values()) f.reset();
    this.rootFilter.reset();
    this.lastBody = null;
    this.lastRoot = null;
    this.bodyLastSeen = -Infinity;
    for (const side of ["left", "right"] as const) {
      this.hands[side].filters.forEach((f) => f.reset());
      this.dropHand(this.hands[side]);
    }
  }

  private dropHand(track: HandTrack): void {
    track.filters.forEach((f) => f.reset());
    track.anchorFilter.reset();
    track.anchor = null;
    track.last = null;
    track.lastSeen = -Infinity;
    track.trackId = null;
  }

  process(obs: MotionObservation): MotionFrame {
    const t = obs.timestamp;
    const tSec = t / 1000;
    const { holdMs, fadeMs } = this.continuity;

    // ---- Body -------------------------------------------------------------
    if (obs.body) {
      if (t - this.bodyLastSeen > holdMs + fadeMs) {
        // Re-acquired after a real loss: start fresh instead of sweeping from stale data.
        for (const f of this.bodyFilters.values()) f.reset();
        this.rootFilter.reset();
      }
      this.lastBody = this.filterBody(obs.body, tSec);
      this.bodyLastSeen = t;
      if (obs.root && isFiniteVec3(obs.root.position)) {
        this.lastRoot = {
          position: this.rootFilter.filter(obs.root.position, tSec),
          confidence: clamp01(obs.root.confidence),
        };
      }
    }
    const bodyAge = Number.isFinite(this.bodyLastSeen) ? t - this.bodyLastSeen : Infinity;
    const bodyFade = fadeFactor(bodyAge, holdMs, fadeMs);
    const body = this.lastBody ? scaleBodyConfidence(this.lastBody, bodyFade) : createNeutralBodyPose();
    const root: RootMotion = this.lastRoot
      ? { position: { ...this.lastRoot.position }, confidence: this.lastRoot.confidence * bodyFade }
      : { position: { x: 0, y: 0, z: -2 }, confidence: 0 };

    // ---- Hands ------------------------------------------------------------
    // The same physical hand (track id) observed on one side must not keep a
    // held copy on the other side: that would show one gesture on both arms
    // for the whole hold+fade window after a side correction.
    for (const side of ["left", "right"] as const) {
      const id = (side === "left" ? obs.leftHand : obs.rightHand)?.meta?.track.trackId;
      const other = this.hands[side === "left" ? "right" : "left"];
      if (id !== undefined && other.trackId === id) this.dropHand(other);
    }
    const leftHand = this.processHand("left", obs.leftHand, body.leftWrist, t, tSec);
    const rightHand = this.processHand("right", obs.rightHand, body.rightWrist, t, tSec);

    // ---- Status -----------------------------------------------------------
    const bodyConfidence =
      CORE_BODY_JOINTS.reduce((acc, n) => acc + body[n].confidence, 0) / CORE_BODY_JOINTS.length;
    let state: TrackingState;
    if (bodyAge > holdMs) state = "lost";
    else if (bodyAge === 0 && bodyConfidence >= this.continuity.trackingConfidence) state = "tracking";
    else state = "partial";

    return {
      schemaVersion: MOTION_FRAME_SCHEMA_VERSION,
      timestamp: t,
      root,
      body,
      leftHand,
      rightHand,
      tracking: {
        state,
        bodyConfidence,
        leftHandConfidence: leftHand?.confidence ?? 0,
        rightHandConfidence: rightHand?.confidence ?? 0,
        bodyAgeMs: finiteAge(bodyAge),
        leftHandAgeMs: finiteAge(t - this.hands.left.lastSeen),
        rightHandAgeMs: finiteAge(t - this.hands.right.lastSeen),
      },
    };
  }

  private filterBody(observed: BodyPose, tSec: number): BodyPose {
    const out = {} as BodyPose;
    for (const name of BODY_JOINT_NAMES) {
      const j = observed[name];
      const prev = this.lastBody?.[name];
      const filter = this.bodyFilters.get(name)!;
      const usable = isFiniteVec3(j.position) && (j.confidence >= this.continuity.minJointConfidence || !prev);
      out[name] = usable
        ? { position: filter.filter(j.position, tSec), confidence: j.confidence }
        : // Unreliable joint: keep its last filtered position, report the low confidence.
          { position: { ...prev!.position }, confidence: isFiniteVec3(j.position) ? j.confidence : 0 };
    }
    return out;
  }

  private processHand(
    side: HandSide,
    observed: HandObservation | null,
    bodyWrist: Joint,
    t: number,
    tSec: number,
  ): HandPose | null {
    const track = this.hands[side];
    const { holdMs, fadeMs } = this.continuity;

    if (observed && handJointList(observed).every((j) => isFiniteVec3(j.position))) {
      if (t - track.lastSeen > holdMs + fadeMs) {
        track.filters.forEach((f) => f.reset());
        track.anchorFilter.reset();
      }
      // Filter the hand SHAPE in wrist-local space, and its position (anchor) separately.
      const origin = observed.wrist.position;
      track.anchor = track.anchorFilter.filter(origin, tSec);
      track.last = mapHandJoints(observed, (j, i) => ({
        position: track.filters[i].filter(sub(j.position, origin), tSec),
        confidence: j.confidence,
      }));
      track.lastSeen = t;
      track.trackId = observed.meta?.track.trackId ?? null;
    }

    if (!track.last) return null;
    const age = t - track.lastSeen;
    const fade = fadeFactor(age, holdMs, fadeMs);
    if (fade <= 0) {
      track.last = null;
      return null;
    }
    // Place the local shape at the hand's own smoothed anchor (the normalizer
    // derives it from the hand's image position); body wrist only as fallback.
    const anchor: Vec3 = track.anchor ?? bodyWrist.position;
    const hand = mapHandJoints(track.last, (j) => ({
      position: add(j.position, anchor),
      confidence: j.confidence * fade,
    }));
    hand.confidence = track.last.confidence * fade;
    return hand;
  }
}

/** 1 during the hold window, then linear fade to 0 over `fadeMs`. */
export function fadeFactor(ageMs: number, holdMs: number, fadeMs: number): number {
  if (!(ageMs > holdMs)) return 1;
  if (!Number.isFinite(ageMs)) return 0;
  return clamp01(1 - (ageMs - holdMs) / Math.max(1, fadeMs));
}

function scaleBodyConfidence(body: BodyPose, factor: number): BodyPose {
  const out = {} as BodyPose;
  for (const name of BODY_JOINT_NAMES) {
    out[name] = { position: { ...body[name].position }, confidence: body[name].confidence * factor };
  }
  return out;
}

const finiteAge = (age: number) => (Number.isFinite(age) ? Math.max(0, age) : -1);
