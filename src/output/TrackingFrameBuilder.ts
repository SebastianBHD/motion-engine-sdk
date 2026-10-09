/**
 * The consumer-facing output stage: (RawTrackingFrame, MotionObservation) → public TrackingFrame.
 *
 * Downstream of every model input — the Body runtime reads the MotionObservation, the Hand runtime the
 * RawTrackingFrame, and neither ever sees anything computed here (enforced by tests/architecture.test.ts).
 *
 *  - image positions: the tracker's normalized UNMIRRORED source-image keypoints (unfiltered)
 *  - body world positions: the normalized observation (pelvis-relative meters, world axes)
 *  - hand world positions: the observation's body-space placement, only when it was derived from the visible body
 *  - hand shape / palm orientation: the tracker's measured hand geometry (always available for a usable hand)
 *  - velocity: VelocityEstimator per point (reset on session / hand track change, invisibility, long gaps)
 */
import type { Vec2, Vec3 } from "@/math/types";
import { RELIABLE_BODY_VISIBILITY } from "@/motion/observationValidity";
import type { MotionObservation } from "@/motion/types";
import type { BodyKeypointName } from "@/tracking/types/keypoints";
import type { RawHand, RawKeypoint, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { bodyFacing, imageDirection, palmFrame } from "./orientation";
import {
  BODY_JOINTS, HAND_JOINTS, type BodyJointName, type HandJointName, type Side, type TrackedBody, type TrackedHand,
  type TrackedPoint, type TrackingFrame,
} from "./types";
import { IMAGE_POSITION_FILTER, VelocityEstimator, WORLD_POSITION_FILTER } from "./velocity";

type PointSample = { image: Vec2; world: Vec3 | null; visible: boolean; confidence: number };

const finiteImage = (k: RawKeypoint) => k.imageFinite !== false && Number.isFinite(k.image.x) && Number.isFinite(k.image.y);
const mid2 = (a: Vec2, b: Vec2): Vec2 => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const toVec3 = (p: Vec2): Vec3 => ({ x: p.x, y: p.y, z: 0 });

/** Velocity state of one point in both spaces. */
class PointMotion {
  private readonly image = new VelocityEstimator(IMAGE_POSITION_FILTER);
  private readonly world = new VelocityEstimator(WORLD_POSITION_FILTER);

  update(s: PointSample, tMs: number): TrackedPoint["velocity"] {
    if (!s.visible) {
      this.reset();
      return null;
    }
    const vi = this.image.update(toVec3(s.image), tMs);
    let vw: Vec3 | null = null;
    if (s.world) vw = this.world.update(s.world, tMs);
    else this.world.reset();
    return vi ? { image: { x: vi.x, y: vi.y }, world: vw } : null;
  }

  reset() {
    this.image.reset();
    this.world.reset();
  }
}

export class TrackingFrameBuilder {
  private sessionId: string | null = null;
  private readonly bodyMotion = new Map<BodyJointName, PointMotion>();
  private readonly handMotion: Record<Side, { trackId: number | null; points: Map<HandJointName, PointMotion> }> = {
    left: { trackId: null, points: new Map() },
    right: { trackId: null, points: new Map() },
  };

  build(raw: RawTrackingFrame, observation: MotionObservation): TrackingFrame {
    if (raw.sessionId !== this.sessionId) {
      this.reset();
      this.sessionId = raw.sessionId;
    }
    const t = raw.timestamp;
    const hands = { left: null as TrackedHand | null, right: null as TrackedHand | null };
    for (const side of ["left", "right"] as const) {
      const rawHand = raw.hands.find((h) => h.side === side) ?? null;
      hands[side] = rawHand ? this.hand(side, rawHand, observation, raw, t) : this.loseHand(side);
    }
    return {
      timestamp: t,
      frameIndex: raw.frameIndex,
      sessionId: raw.sessionId,
      image: { width: raw.image.width, height: raw.image.height },
      body: this.body(raw, observation, t),
      hands,
    };
  }

  reset(): void {
    for (const m of this.bodyMotion.values()) m.reset();
    for (const side of ["left", "right"] as const) this.loseHand(side);
    this.sessionId = null;
  }

  private body(raw: RawTrackingFrame, observation: MotionObservation, t: number): TrackedBody | null {
    const rb = raw.body;
    const ob = observation.body;
    if (!rb || !ob) {
      for (const m of this.bodyMotion.values()) m.reset();
      return null;
    }
    const k = rb.keypoints;
    const sample = (name: BodyKeypointName): PointSample => {
      const kp = k[name];
      const conf = kp.confidence;
      return { image: { ...kp.image }, world: { ...ob[name].position }, visible: finiteImage(kp) && conf >= RELIABLE_BODY_VISIBILITY, confidence: conf };
    };
    const derived = (a: BodyKeypointName, b: BodyKeypointName, world: Vec3): PointSample => {
      const sa = sample(a), sb = sample(b);
      return { image: mid2(sa.image, sb.image), world: { ...world }, visible: sa.visible && sb.visible, confidence: Math.min(sa.confidence, sb.confidence) };
    };
    const samples = {} as Record<BodyJointName, PointSample>;
    for (const name of BODY_JOINTS) {
      samples[name] = name === "neck" ? derived("leftShoulder", "rightShoulder", ob.neck.position)
        : name === "pelvis" ? derived("leftHip", "rightHip", ob.pelvis.position)
          : sample(name);
    }
    const joints = {} as Record<BodyJointName, TrackedPoint>;
    for (const name of BODY_JOINTS) {
      let m = this.bodyMotion.get(name);
      if (!m) this.bodyMotion.set(name, (m = new PointMotion()));
      const s = samples[name];
      joints[name] = { ...s, velocity: m.update(s, t) };
    }
    const facing = samples.leftShoulder.visible && samples.rightShoulder.visible
      ? bodyFacing(samples.leftShoulder.world!, samples.rightShoulder.world!) : null;
    const root = observation.root ? { position: { ...observation.root.position }, confidence: observation.root.confidence } : null;
    return { joints, facing, root };
  }

  private hand(side: Side, rh: RawHand, observation: MotionObservation, raw: RawTrackingFrame, t: number): TrackedHand {
    const state = this.handMotion[side];
    if (state.trackId !== rh.track.trackId) {
      for (const m of state.points.values()) m.reset();
      state.trackId = rh.track.trackId;
    }
    const obs = side === "left" ? observation.leftHand : observation.rightHand;
    const placed = obs && (obs.meta.anchor === "imageProjected" || obs.meta.anchor === "bodyWrist");
    const valid = rh.quality.valid;
    const k = rh.keypoints;
    const placedWorld = (name: HandJointName): Vec3 | null => {
      if (!placed || !obs) return null;
      if (name === "wrist") return { ...obs.wrist.position };
      const finger = name.startsWith("thumb") ? obs.thumb : name.startsWith("index") ? obs.index : name.startsWith("middle") ? obs.middle : name.startsWith("ring") ? obs.ring : obs.pinky;
      const part = name.replace(/^(thumb|index|middle|ring|pinky)/, "").toLowerCase() as keyof typeof finger;
      return { ...(finger as Record<string, { position: Vec3 }>)[part].position };
    };
    const joints = {} as Record<HandJointName, TrackedPoint>;
    for (const name of HAND_JOINTS) {
      const kp = k[name];
      const visible = valid && finiteImage(kp);
      const s: PointSample = { image: { ...kp.image }, world: placedWorld(name), visible, confidence: visible ? 1 : 0 };
      let m = state.points.get(name);
      if (!m) state.points.set(name, (m = new PointMotion()));
      joints[name] = { ...s, velocity: m.update(s, t) };
    }
    const shapeOk = rh.quality.finite && rh.quality.geometryOk;
    const shape = shapeOk ? Object.fromEntries(HAND_JOINTS.map((n) => [n, {
      x: k[n].world.x - k.wrist.world.x, y: k[n].world.y - k.wrist.world.y, z: k[n].world.z - k.wrist.world.z,
    }])) as Record<HandJointName, Vec3> : null;
    const bases = [k.wrist, k.indexMcp, k.middleMcp, k.ringMcp, k.pinkyMcp];
    const center = { x: bases.reduce((s, p) => s + p.image.x, 0) / bases.length, y: bases.reduce((s, p) => s + p.image.y, 0) / bases.length };
    const dir = imageDirection(k.wrist.image, k.middleMcp.image, raw.image);
    const frame = shapeOk ? palmFrame(side, k.wrist.world, k.indexMcp.world, k.middleMcp.world, k.pinkyMcp.world) : null;
    return {
      side,
      trackId: rh.track.trackId,
      joints,
      shape,
      palm: {
        center,
        imageDirection: dir?.direction ?? null,
        imageAngle: dir?.angle ?? null,
        normal: frame?.normal ?? null,
        direction: frame?.direction ?? null,
      },
      worldPlacement: placed ? "estimated" : "unavailable",
      quality: { valid, truncated: rh.quality.truncated, tooSmall: rh.quality.tooSmall, size: rh.quality.imageSize },
    };
  }

  private loseHand(side: Side): null {
    const state = this.handMotion[side];
    for (const m of state.points.values()) m.reset();
    state.trackId = null;
    return null;
  }
}
