/**
 * RawTrackingFrame → MotionObservation (normalized, unsmoothed; see
 * motion/types/MotionObservation.ts).
 *
 *  - Body re-origined at the pelvis (hip midpoint).
 *  - Axial joints (spine, chest, neck, head) derived from measured keypoints.
 *  - Hand shapes (tracker hand-center origin) placed in body space from the
 *    hand's IMAGE position (see handAnchoring.ts), falling back to the body
 *    wrist → one coherent space for body + hands.
 *  - Approximate root translation from image geometry.
 *
 * Tracker-agnostic: consumes only RawTrackingFrame.
 */
import type { Vec3 } from "@/math/types";
import { add, isFiniteVec3, lerp, midpoint, sub } from "@/math/vec3";
import type { RawBody, RawHand, RawKeypoint, RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import type {
  BodyJointName,
  BodyPose,
  HandAnchor,
  HandObservation,
  HandPose,
  HandSide,
  Joint,
  MotionObservation,
} from "../types";
import { createNeutralBodyPose } from "../neutral";
import { estimateRootPosition } from "./rootEstimation";
import { imageScaleFromShoulders, projectHandWrist } from "./handAnchoring";
import { BODY_THRESHOLDS } from "@/tracking/trackingThresholds";

export type { MotionObservation };

export type NormalizerOptions = {
  /** Assumed horizontal field of view of the webcam, used only for root depth. */
  cameraHfovDeg: number;
  /** Body wrist confidence needed to (re)anchor a hand to it. */
  minWristAnchorConfidence: number;
};

export const DEFAULT_NORMALIZER_OPTIONS: NormalizerOptions = {
  cameraHfovDeg: 65,
  minWristAnchorConfidence: BODY_THRESHOLDS.HAND_ANCHOR_WRIST_VISIBILITY,
};

const joint = (position: Vec3, confidence: number): Joint => ({
  position,
  confidence: Number.isFinite(confidence) ? Math.min(1, Math.max(0, confidence)) : 0,
});

export function normalizeBody(raw: RawBody): BodyPose | null {
  const k = raw.keypoints;
  const pelvisWorld = midpoint(k.leftHip.world, k.rightHip.world);
  if (!isFiniteVec3(pelvisWorld)) return null;
  const rel = (p: RawKeypoint): Joint => joint(sub(p.world, pelvisWorld), p.confidence);

  const shoulderMid = sub(midpoint(k.leftShoulder.world, k.rightShoulder.world), pelvisWorld);
  const hipConf = Math.min(k.leftHip.confidence, k.rightHip.confidence);
  const shoulderConf = Math.min(k.leftShoulder.confidence, k.rightShoulder.confidence);
  const torsoConf = Math.min(hipConf, shoulderConf);
  const origin = { x: 0, y: 0, z: 0 };

  const body: BodyPose = {
    pelvis: joint(origin, hipConf),
    spine: joint(lerp(origin, shoulderMid, 1 / 3), torsoConf),
    chest: joint(lerp(origin, shoulderMid, 2 / 3), torsoConf),
    neck: joint(shoulderMid, shoulderConf),
    head: joint(
      sub(midpoint(k.leftEar.world, k.rightEar.world), pelvisWorld),
      Math.min(k.leftEar.confidence, k.rightEar.confidence),
    ),
    nose: rel(k.nose),
    leftEye: rel(k.leftEye),
    rightEye: rel(k.rightEye),
    leftEar: rel(k.leftEar),
    rightEar: rel(k.rightEar),
    leftShoulder: rel(k.leftShoulder),
    leftElbow: rel(k.leftElbow),
    leftWrist: rel(k.leftWrist),
    rightShoulder: rel(k.rightShoulder),
    rightElbow: rel(k.rightElbow),
    rightWrist: rel(k.rightWrist),
    leftIndexKnuckle: rel(k.leftIndexKnuckle),
    leftPinkyKnuckle: rel(k.leftPinkyKnuckle),
    leftThumbKnuckle: rel(k.leftThumbKnuckle),
    rightIndexKnuckle: rel(k.rightIndexKnuckle),
    rightPinkyKnuckle: rel(k.rightPinkyKnuckle),
    rightThumbKnuckle: rel(k.rightThumbKnuckle),
    leftHip: rel(k.leftHip),
    leftKnee: rel(k.leftKnee),
    leftAnkle: rel(k.leftAnkle),
    leftHeel: rel(k.leftHeel),
    leftToe: rel(k.leftToe),
    rightHip: rel(k.rightHip),
    rightKnee: rel(k.rightKnee),
    rightAnkle: rel(k.rightAnkle),
    rightHeel: rel(k.rightHeel),
    rightToe: rel(k.rightToe),
  };
  for (const name of Object.keys(body) as BodyJointName[]) {
    if (!isFiniteVec3(body[name].position)) return null;
  }
  return body;
}

/** Hand keypoints translated so the hand wrist lands on `anchor`. */
export function anchorHand(raw: RawHand, anchor: Vec3): HandPose {
  const k = raw.keypoints;
  const offset = sub(anchor, k.wrist.world);
  const j = (p: RawKeypoint): Joint => joint(add(p.world, offset), p.confidence);
  return {
    wrist: j(k.wrist),
    thumb: { cmc: j(k.thumbCmc), mcp: j(k.thumbMcp), ip: j(k.thumbIp), tip: j(k.thumbTip) },
    index: { mcp: j(k.indexMcp), pip: j(k.indexPip), dip: j(k.indexDip), tip: j(k.indexTip) },
    middle: { mcp: j(k.middleMcp), pip: j(k.middlePip), dip: j(k.middleDip), tip: j(k.middleTip) },
    ring: { mcp: j(k.ringMcp), pip: j(k.ringPip), dip: j(k.ringDip), tip: j(k.ringTip) },
    pinky: { mcp: j(k.pinkyMcp), pip: j(k.pinkyPip), dip: j(k.pinkyDip), tip: j(k.pinkyTip) },
    confidence: Math.min(1, Math.max(0, raw.score)),
  };
}

/**
 * Stateful only in one respect: it remembers the last reliable body wrist per
 * side, so a hand seen while its body wrist is momentarily unreliable is still
 * anchored plausibly. Deterministic for a given input sequence.
 */
export class MotionNormalizer {
  private readonly options: NormalizerOptions;
  private readonly lastWrist: Record<HandSide, Vec3>;
  private readonly hasReliableWrist: Record<HandSide, boolean> = { left: false, right: false };

  constructor(options: Partial<NormalizerOptions> = {}) {
    this.options = { ...DEFAULT_NORMALIZER_OPTIONS, ...options };
    const neutral = createNeutralBodyPose();
    this.lastWrist = { left: neutral.leftWrist.position, right: neutral.rightWrist.position };
  }

  normalize(raw: RawTrackingFrame): MotionObservation {
    const body = raw.body ? normalizeBody(raw.body) : null;
    const root = raw.body && body ? estimateRootPosition(raw.body, raw.image, this.options.cameraHfovDeg) : null;

    const imageScale =
      raw.body && body ? imageScaleFromShoulders(raw.body, body, raw.image, this.options.cameraHfovDeg) : null;
    let leftHand: HandObservation | null = null;
    let rightHand: HandObservation | null = null;
    for (const hand of raw.hands) {
      const side = hand.side;
      const bodyWrist = body?.[side === "left" ? "leftWrist" : "rightWrist"];
      let anchor: HandAnchor;
      if (bodyWrist && bodyWrist.confidence >= this.options.minWristAnchorConfidence) {
        this.lastWrist[side] = bodyWrist.position;
        this.hasReliableWrist[side] = true;
        anchor = "bodyWrist";
      } else {
        anchor = this.hasReliableWrist[side] ? "lastReliableWrist" : "neutralWrist";
      }
      // Preferred: the hand's own (precise) image position, scaled by the shoulders.
      let anchorPoint = this.lastWrist[side];
      if (imageScale) {
        const projected = projectHandWrist(hand.keypoints.wrist.image, anchorPoint.z, imageScale, raw.image);
        if (projected) {
          anchorPoint = projected;
          anchor = "imageProjected";
        }
      }
      const observed: HandObservation = {
        ...anchorHand(hand, anchorPoint),
        meta: { side, detection: hand.detection, quality: hand.quality, track: hand.track, anchor },
      };
      if (side === "left") leftHand = observed;
      else rightHand = observed;
    }
    return {
      timestamp: raw.timestamp,
      frameIndex: raw.frameIndex,
      sessionId: raw.sessionId,
      body,
      root,
      leftHand,
      rightHand,
      ...(raw.diagnostics ? { diagnostics: raw.diagnostics } : {}),
      ...(raw.handAssignment ? { handAssignment: raw.handAssignment } : {}),
    };
  }

  reset(): void {
    const neutral = createNeutralBodyPose();
    this.lastWrist.left = neutral.leftWrist.position;
    this.lastWrist.right = neutral.rightWrist.position;
    this.hasReliableWrist.left = false;
    this.hasReliableWrist.right = false;
  }
}
