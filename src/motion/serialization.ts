/**
 * MotionFrame ⇄ JSON, for debugging, test fixtures and future dataset
 * inspection. Contains motion data only — never images.
 */
import {
  BODY_JOINT_NAMES,
  FINGER_NAMES,
  MOTION_FRAME_SCHEMA_VERSION,
  type HandPose,
  type Joint,
  type MotionFrame,
} from "./types";
import { fingerChain } from "./topology";

export type SerializeOptions = {
  /** Decimal places for numbers (default: full precision). */
  precision?: number;
  /** Pretty-print indentation. */
  indent?: number;
};

export function serializeMotionFrame(frame: MotionFrame, options: SerializeOptions = {}): string {
  const { precision, indent } = options;
  const replacer =
    precision === undefined
      ? undefined
      : (_key: string, value: unknown) =>
          typeof value === "number" && !Number.isInteger(value) ? Number(value.toFixed(precision)) : value;
  return JSON.stringify(frame, replacer, indent);
}

export class MotionFrameParseError extends Error {}

const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

function assertJoint(j: unknown, path: string): asserts j is Joint {
  const joint = j as Joint | undefined;
  if (
    !joint ||
    typeof joint !== "object" ||
    !joint.position ||
    !isNum(joint.position.x) ||
    !isNum(joint.position.y) ||
    !isNum(joint.position.z) ||
    !isNum(joint.confidence)
  ) {
    throw new MotionFrameParseError(`Invalid joint at ${path}`);
  }
}

function assertHand(h: unknown, path: string): asserts h is HandPose | null {
  if (h === null) return;
  const hand = h as HandPose;
  if (!hand || typeof hand !== "object" || !isNum(hand.confidence)) throw new MotionFrameParseError(`Invalid hand at ${path}`);
  assertJoint(hand.wrist, `${path}.wrist`);
  for (const finger of FINGER_NAMES) {
    if (!hand[finger]) throw new MotionFrameParseError(`Missing ${path}.${finger}`);
    fingerChain(hand, finger).forEach((j, i) => assertJoint(j, `${path}.${finger}[${i}]`));
  }
}

/** Parses and validates a serialized MotionFrame (throws MotionFrameParseError). */
export function parseMotionFrame(json: string): MotionFrame {
  let data: MotionFrame;
  try {
    data = JSON.parse(json);
  } catch (err) {
    throw new MotionFrameParseError(`Not JSON: ${(err as Error).message}`);
  }
  if (!data || data.schemaVersion !== MOTION_FRAME_SCHEMA_VERSION) {
    throw new MotionFrameParseError(`Unsupported schemaVersion ${String(data?.schemaVersion)}`);
  }
  if (!isNum(data.timestamp)) throw new MotionFrameParseError("Invalid timestamp");
  if (!data.root || !isNum(data.root.confidence)) throw new MotionFrameParseError("Invalid root");
  assertJoint({ position: data.root.position, confidence: data.root.confidence }, "root");
  if (!data.body) throw new MotionFrameParseError("Missing body");
  for (const name of BODY_JOINT_NAMES) assertJoint(data.body[name], `body.${name}`);
  assertHand(data.leftHand, "leftHand");
  assertHand(data.rightHand, "rightHand");
  const s = data.tracking?.state;
  if (s !== "tracking" && s !== "partial" && s !== "lost") throw new MotionFrameParseError("Invalid tracking state");
  return data;
}
