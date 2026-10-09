/**
 * Synthetic NTU `.skeleton` TEXT for tests (source format, Kinect camera space, meters).
 * Tests feed it through the real parser, so the whole chain is exercised.
 */
import { NTU_JOINTS, type NtuJointName } from "./ntuJoints";

type XYZ = readonly [number, number, number];

/**
 * A person facing the sensor at 3 m. Kinect +X is the SENSOR's left = the performer's RIGHT,
 * so right-side joints have x > 0. Height 1.46 m, width 0.44 m, shoulder width 0.32 m.
 */
export const KINECT_PERSON: Readonly<Record<NtuJointName, XYZ>> = Object.freeze({
  SpineBase: [0, 0, 3],
  SpineMid: [0, 0.26, 3],
  Neck: [0, 0.52, 3],
  Head: [0, 0.63, 3],
  ShoulderLeft: [-0.16, 0.45, 3],
  ElbowLeft: [-0.2, 0.2, 3],
  WristLeft: [-0.22, -0.03, 3],
  HandLeft: [-0.22, -0.1, 3],
  ShoulderRight: [0.16, 0.45, 3],
  ElbowRight: [0.2, 0.2, 3],
  WristRight: [0.22, -0.03, 3],
  HandRight: [0.22, -0.1, 3],
  HipLeft: [-0.08, 0, 3],
  KneeLeft: [-0.09, -0.4, 3],
  AnkleLeft: [-0.09, -0.78, 3],
  FootLeft: [-0.09, -0.83, 2.9],
  HipRight: [0.08, 0, 3],
  KneeRight: [0.09, -0.4, 3],
  AnkleRight: [0.09, -0.78, 3],
  FootRight: [0.09, -0.83, 2.9],
  SpineShoulder: [0, 0.45, 3],
  HandTipLeft: [-0.22, -0.17, 3],
  ThumbLeft: [-0.2, -0.12, 3],
  HandTipRight: [0.22, -0.17, 3],
  ThumbRight: [0.2, -0.12, 3],
});

export type JointOverride = { ts?: 0 | 1 | 2; pos?: XYZ };

export type BodySpec = {
  id: string;
  /** Scale about SpineBase, then offset (camera space). */
  scale?: XYZ;
  offset?: XYZ;
  bodyTs?: 0 | 2;
  joints?: Partial<Record<NtuJointName, JointOverride>>;
};

/** Short and wide (0.29 m tall, aspect ≈ 2.2): an obvious Kinect ghost. */
export const OBVIOUS_GHOST = { scale: [1.6, 0.2, 1], offset: [1.2, -0.3, 1.2] } as const satisfies Omit<BodySpec, "id">;
/** Plausible size but not person-like (0.51 m tall, aspect ≈ 1.4) — like the real S001/P002 ghost. */
export const SUBTLE_GHOST = { scale: [1.6, 0.35, 1], offset: [1.2, -0.3, 1.2] } as const satisfies Omit<BodySpec, "id">;

function bodyLines(b: BodySpec): string[] {
  const [sx, sy, sz] = b.scale ?? [1, 1, 1];
  const [ox, oy, oz] = b.offset ?? [0, 0, 0];
  const base = KINECT_PERSON.SpineBase;
  const lines = [`${b.id} 0 1 1 1 1 0 0.01 -0.02 ${b.bodyTs ?? 2}`, "25"];
  for (const name of NTU_JOINTS) {
    const o = b.joints?.[name];
    const p = KINECT_PERSON[name];
    const [x, y, z] = o?.pos ?? [
      base[0] + (p[0] - base[0]) * sx + ox,
      base[1] + (p[1] - base[1]) * sy + oy,
      base[2] + (p[2] - base[2]) * sz + oz,
    ];
    lines.push(`${x} ${y} ${z} 256.5 212.25 960.125 540.5 0 0 0 1 ${o?.ts ?? 2}`);
  }
  return lines;
}

/** One entry per frame: the bodies present in that frame. CRLF like the real files. */
export function ntuText(frames: readonly (readonly BodySpec[])[]): string {
  const lines = [String(frames.length)];
  for (const bodies of frames) {
    lines.push(String(bodies.length));
    for (const b of bodies) lines.push(...bodyLines(b));
  }
  return lines.join("\r\n") + "\r\n";
}

export const repeat = <T>(n: number, f: (i: number) => T): T[] => Array.from({ length: n }, (_, i) => f(i));

export const FILE = "S001C001P001R001A001.skeleton";
