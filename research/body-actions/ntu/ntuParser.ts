/**
 * Strict parser for NTU RGB+D `.skeleton` text (one recording). Pure: text in, raw
 * structures out — no file system, no interpretation (see ntuAdapter.ts for semantics).
 *
 *   <frameCount>
 *   per frame:  <bodyCount>
 *     per body: <bodyID clippedEdges handLeftConfidence handLeftState handRightConfidence
 *                handRightState isRestricted leanX leanY trackingState>                 10 tokens
 *               <jointCount>                                                          must be 25
 *               per joint: <x y z depthX depthY colorX colorY oW oX oY oZ trackingState> 12 tokens
 *
 * Every count is read, every record traversed, every token checked against a strict
 * grammar (no `Number("")` = 0, no hex, no Infinity). The only non-finite token accepted
 * is the literal `NaN` that NTU stores in 2D projection fields. Lines may end in CRLF.
 * Anything else — truncation, wrong token counts, a joint count ≠ 25, unknown tracking
 * states, non-blank content after the last frame — throws NtuParseError. Nothing is
 * ever fabricated or defaulted.
 */
import { NTU_JOINT_COUNT, type NtuTrackingState } from "./ntuJoints";
import type { NtuBody, NtuFrame, NtuJoint, NtuSequence, NtuSequenceMeta } from "./ntuTypes";

export type NtuParseErrorKind =
  | "badFileName"
  | "truncated"
  | "badCount"
  | "badTokenCount"
  | "badNumber"
  | "badJointCount"
  | "badTrackingState"
  | "trailingContent";

export class NtuParseError extends Error {
  constructor(
    readonly kind: NtuParseErrorKind,
    readonly line: number | null,
    detail: string,
  ) {
    super(`${kind}${line === null ? "" : ` (line ${line})`}: ${detail}`);
    this.name = "NtuParseError";
  }
}

const FILE_NAME = /^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})(?:\.skeleton)?$/;
const UINT = /^\d+$/;
const FLOAT = /^[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/;
const BODY_TOKENS = 10;
const JOINT_TOKENS = 12;

/** `S001C002P003R002A013[.skeleton]` (basename) → metadata. */
export function parseNtuFileName(fileName: string): NtuSequenceMeta {
  const m = FILE_NAME.exec(fileName);
  if (!m) throw new NtuParseError("badFileName", null, JSON.stringify(fileName));
  return {
    name: fileName.replace(/\.skeleton$/, ""),
    setup: Number(m[1]),
    camera: Number(m[2]),
    performer: Number(m[3]),
    replication: Number(m[4]),
    action: Number(m[5]),
  };
}

export function parseNtuSkeleton(text: string, fileName: string): NtuSequence {
  const meta = parseNtuFileName(fileName);
  const lines = text.split("\n");
  let end = lines.length;
  while (end > 0 && lines[end - 1].trim() === "") end--; // trailing blank lines = end of file
  let pos = 0;

  const next = (what: string): string => {
    if (pos >= end) throw new NtuParseError("truncated", pos + 1, `end of file while reading ${what}`);
    const raw = lines[pos++];
    return raw.endsWith("\r") ? raw.slice(0, -1) : raw;
  };
  const count = (what: string): number => {
    const s = next(what).trim();
    if (!UINT.test(s)) throw new NtuParseError("badCount", pos, `${what}: ${JSON.stringify(s.slice(0, 40))}`);
    return Number(s);
  };
  const tokens = (what: string, n: number): string[] => {
    const t = next(what).trim().split(" ");
    if (t.length !== n) throw new NtuParseError("badTokenCount", pos, `${what}: ${t.length} tokens, expected ${n}`);
    return t;
  };
  const float = (s: string, what: string): number => {
    if (FLOAT.test(s)) return Number(s);
    if (s === "NaN") return Number.NaN;
    throw new NtuParseError("badNumber", pos, `${what}: ${JSON.stringify(s)}`);
  };
  const uint = (s: string, what: string): number => {
    if (!UINT.test(s)) throw new NtuParseError("badNumber", pos, `${what}: ${JSON.stringify(s)}`);
    return Number(s);
  };
  const state = (s: string, what: string): NtuTrackingState => {
    if (s !== "0" && s !== "1" && s !== "2") throw new NtuParseError("badTrackingState", pos, `${what}: ${JSON.stringify(s)}`);
    return Number(s) as NtuTrackingState;
  };

  const frameCount = count("frameCount");
  const frames: NtuFrame[] = [];
  for (let f = 0; f < frameCount; f++) {
    const bodyCount = count(`bodyCount of frame ${f}`);
    const bodies: NtuBody[] = [];
    for (let b = 0; b < bodyCount; b++) {
      const t = tokens(`body ${b} of frame ${f}`, BODY_TOKENS);
      if (!UINT.test(t[0])) throw new NtuParseError("badNumber", pos, `bodyID: ${JSON.stringify(t[0])}`);
      const body: NtuBody = {
        bodyId: t[0],
        clippedEdges: uint(t[1], "clippedEdges"),
        handLeftConfidence: uint(t[2], "handLeftConfidence"),
        handLeftState: uint(t[3], "handLeftState"),
        handRightConfidence: uint(t[4], "handRightConfidence"),
        handRightState: uint(t[5], "handRightState"),
        isRestricted: uint(t[6], "isRestricted"),
        leanX: float(t[7], "leanX"),
        leanY: float(t[8], "leanY"),
        trackingState: state(t[9], "body trackingState"),
        joints: [],
      };
      const jointCount = count(`jointCount of body ${b} frame ${f}`);
      if (jointCount !== NTU_JOINT_COUNT) {
        throw new NtuParseError("badJointCount", pos, `${jointCount} joints, expected ${NTU_JOINT_COUNT}`);
      }
      for (let j = 0; j < jointCount; j++) {
        const v = tokens(`joint ${j} of body ${b} frame ${f}`, JOINT_TOKENS);
        const joint: NtuJoint = {
          x: float(v[0], "x"),
          y: float(v[1], "y"),
          z: float(v[2], "z"),
          depthX: float(v[3], "depthX"),
          depthY: float(v[4], "depthY"),
          colorX: float(v[5], "colorX"),
          colorY: float(v[6], "colorY"),
          orientationW: float(v[7], "orientationW"),
          orientationX: float(v[8], "orientationX"),
          orientationY: float(v[9], "orientationY"),
          orientationZ: float(v[10], "orientationZ"),
          trackingState: state(v[11], "joint trackingState"),
        };
        body.joints.push(joint);
      }
      bodies.push(body);
    }
    frames.push({ frameIndex: f, bodies });
  }
  if (pos < end) throw new NtuParseError("trailingContent", pos + 1, `${end - pos} non-blank line(s) after the last frame`);
  return { meta, frames };
}
