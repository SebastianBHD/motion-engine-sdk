/**
 * Deterministic, MediaPipe-like MotionObservation streams for Body runtime regression tests.
 * Everything is derived from a seeded PRNG: identical options → identical observations, bit for bit.
 *
 * What it imitates (the live conditions under which Body V1 misbehaves):
 *  - jittered ~30 Hz tracker timestamps with occasional long frames,
 *  - small tracker noise and a slow idle sway (a person "doing nothing"),
 *  - lower-body visibility hovering around the 0.5 validity threshold (legs partly out of frame),
 *  - occasional single-frame body dropouts.
 */
import type { Vec3 } from "@/math/types";
import { MotionPipeline } from "@/motion/MotionPipeline";
import type { MotionFrame, MotionObservation } from "@/motion/types";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { BODY_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import { rawBody, rawFrame, rawHand } from "./raw";

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export type BodyStreamOptions = {
  seed?: number;
  durationMs?: number;
  startMs?: number;
  sessionId?: string;
  /** Uniform ± jitter of the inter-frame interval (ms). */
  jitterMs?: number;
  /** Probability of a long (+40 ms) frame. */
  longFrameRate?: number;
  /** Probability that a frame has no body at all. */
  dropoutRate?: number;
  /** Lower-body (knees/ankles) visibility hovers around the 0.5 threshold. */
  flickeringLegs?: boolean;
  /** Global body movement amplitude (m); 0 = perfectly still apart from noise. */
  swayM?: number;
  /** Per-joint tracker noise (m). */
  noiseM?: number;
  /** Add both tracked hands (for Body + Hand runtime isolation tests). */
  hands?: boolean;
  /** Fixed visibility for knees/ankles/feet (e.g. 0 = legs out of frame); overrides flickeringLegs. */
  legConfidence?: number;
  /** Fixed visibility for the hips (0 = only the upper body is visible). */
  hipConfidence?: number;
  /** Right forearm waves side to side at 1.5 Hz (a synthetic "moving" scenario; not a real action recording). */
  wave?: boolean;
};

export type StreamFrame = { raw: RawTrackingFrame; observation: MotionObservation; motion: MotionFrame };

const LEGS = new Set(["leftKnee", "rightKnee", "leftAnkle", "rightAnkle", "leftHeel", "rightHeel", "leftFootIndex", "rightFootIndex"]);

export function bodyStream(options: BodyStreamOptions = {}): StreamFrame[] {
  const o = {
    seed: 7, durationMs: 6000, startMs: 1000, sessionId: "stream", jitterMs: 8, longFrameRate: 0.03,
    dropoutRate: 0.02, flickeringLegs: true, swayM: 0.02, noiseM: 0.004, hands: false, wave: false, ...options,
  };
  const rand = mulberry32(o.seed);
  const pipeline = new MotionPipeline();
  const out: StreamFrame[] = [];
  let t = o.startMs;
  let frameIndex = 0;
  while (t < o.startMs + o.durationMs) {
    const s = (t - o.startMs) / 1000;
    let body = null;
    if (rand() >= o.dropoutRate) {
      const sway: Vec3 = { x: o.swayM * Math.sin(2 * Math.PI * 0.3 * s), y: 0, z: 0 };
      const overrides: Partial<Record<string, Vec3>> = {};
      if (o.wave) {
        const a = 0.25 * Math.sin(2 * Math.PI * 1.5 * s);
        overrides.rightElbow = { x: -0.44, y: 0.55, z: 0.05 };
        overrides.rightWrist = { x: -0.44 + a, y: 0.8, z: 0.05 };
      }
      body = rawBody(overrides, sway);
      for (const name of BODY_KEYPOINT_NAMES) {
        const k = body.keypoints[name];
        k.world = { x: k.world.x + (rand() - 0.5) * 2 * o.noiseM, y: k.world.y + (rand() - 0.5) * 2 * o.noiseM, z: k.world.z + (rand() - 0.5) * 2 * o.noiseM };
        if (o.flickeringLegs && LEGS.has(name)) k.confidence = 0.5 + 0.12 * Math.sin(2 * Math.PI * 0.7 * s + name.length) + (rand() - 0.5) * 0.2;
        if (o.legConfidence !== undefined && LEGS.has(name)) k.confidence = o.legConfidence;
        if (o.hipConfidence !== undefined && (name === "leftHip" || name === "rightHip")) k.confidence = o.hipConfidence;
      }
    }
    const raw = rawFrame(t, { sessionId: o.sessionId, body, frameIndex: frameIndex++, hands: o.hands ? [rawHand("left"), rawHand("right")] : [] });
    const step = pipeline.step(raw);
    out.push({ raw, observation: step.observation, motion: step.frame });
    t += 1000 / 30 + (rand() - 0.5) * 2 * o.jitterMs + (rand() < o.longFrameRate ? 40 : 0);
  }
  return out;
}

/** FNV-1a (32 bit) over the raw little-endian float32 bytes. Mirrored in Python (research/body-actions/training/body_recording.py). */
export { fnv1aFloat32 } from "@/perception/bodyActions/diagnostics/tensorHash";
