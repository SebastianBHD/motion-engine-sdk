/**
 * NTUAdapter: coordinate conversion, 25→15 mapping, tracking-state / zero-position policy,
 * body-level rejection, missingness — and how Preprocessing V1 (unchanged) consumes it.
 */
import { describe, expect, it } from "vitest";
import { BODY_JOINT_INDEX as J, CANONICAL_BODY_JOINTS, NTU_KINECT_V2_SOURCE_JOINTS } from "@/perception/canonical/canonicalBodySpec";
import { CANONICAL_RATE_HZ, RUNTIME_BODY_MIN_VISIBILITY } from "@/perception/constants";
import {
  NTU_JOINT_CONFIDENCE,
  NTU_JOINTS_USED,
  NTU_TO_CANONICAL,
  adaptNtuSequence,
  canonicalBodyFromNtuBody,
  interpretNtuJoint,
  ntuCanonicalBodyFrames,
  ntuFrameTimestampMs,
  ntuToCanonicalPosition,
} from "./ntuAdapter";
import { NTU_JOINT, type NtuJointName } from "./ntuJoints";
import { parseNtuSkeleton } from "./ntuParser";
import type { NtuBody, NtuJoint } from "./ntuTypes";
import { gridTimeMs } from "@/perception/temporal/grid";
import { buildBodyWindow } from "@/perception/windows";
import { FILE, KINECT_PERSON, ntuText, repeat, type BodySpec } from "./ntuBuilders";

const parse = (frames: BodySpec[][]) => parseNtuSkeleton(ntuText(frames), FILE);
const oneBody = (spec: Omit<BodySpec, "id"> = {}): NtuBody => parse([[{ id: "7", ...spec }]]).frames[0].bodies[0];
const convert = (spec: Omit<BodySpec, "id"> = {}) => {
  const c = canonicalBodyFromNtuBody(oneBody(spec), 0, "seq");
  if (!c.ok) throw new Error(c.reason);
  return c;
};
const joint = (x: number, y: number, z: number, trackingState: 0 | 1 | 2 = 2): NtuJoint => ({
  x, y, z, depthX: 0, depthY: 0, colorX: 0, colorY: 0, orientationW: 0, orientationX: 0, orientationY: 0, orientationZ: 0, trackingState,
});
const canon = (name: NtuJointName) => {
  const [x, y, z] = KINECT_PERSON[name];
  return { x: 0 - x, y, z: 0 - z };
};

describe("coordinate conversion (−x, y, −z)", () => {
  it("origin and each axis", () => {
    expect(ntuToCanonicalPosition({ x: 0, y: 0, z: 0 })).toEqual({ x: 0, y: 0, z: 0 });
    expect(Object.is(ntuToCanonicalPosition({ x: 0, y: 0, z: 0 }).x, -0)).toBe(false); // no −0
    expect(ntuToCanonicalPosition({ x: 1, y: 0, z: 0 })).toEqual({ x: -1, y: 0, z: 0 });
    expect(ntuToCanonicalPosition({ x: -1, y: 0, z: 0 })).toEqual({ x: 1, y: 0, z: 0 });
    expect(ntuToCanonicalPosition({ x: 0, y: 1, z: 0 })).toEqual({ x: 0, y: 1, z: 0 });
    expect(ntuToCanonicalPosition({ x: 0, y: -1, z: 0 })).toEqual({ x: 0, y: -1, z: 0 });
    expect(ntuToCanonicalPosition({ x: 0, y: 0, z: 3.25 })).toEqual({ x: 0, y: 0, z: -3.25 });
  });

  it("is a proper rotation (det +1): handedness kept, distances in meters preserved", () => {
    const e = [ntuToCanonicalPosition({ x: 1, y: 0, z: 0 }), ntuToCanonicalPosition({ x: 0, y: 1, z: 0 }), ntuToCanonicalPosition({ x: 0, y: 0, z: 1 })];
    const det =
      e[0].x * (e[1].y * e[2].z - e[1].z * e[2].y) - e[0].y * (e[1].x * e[2].z - e[1].z * e[2].x) + e[0].z * (e[1].x * e[2].y - e[1].y * e[2].x);
    expect(det).toBe(1);
    const a = ntuToCanonicalPosition({ x: 0.16, y: 0.45, z: 3 });
    const b = ntuToCanonicalPosition({ x: -0.16, y: 0.45, z: 3 });
    expect(Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)).toBeCloseTo(0.32, 12);
  });

  it("a performer facing the sensor ends up facing +Z with anatomical left on +X and head up", () => {
    const f = convert().frame;
    expect(f.joints[J.leftShoulder].position.x).toBeGreaterThan(0);
    expect(f.joints[J.rightShoulder].position.x).toBeLessThan(0);
    expect(f.joints[J.leftWrist].position.x).toBeGreaterThan(f.joints[J.rightWrist].position.x);
    expect(f.joints[J.head].position.y).toBeGreaterThan(f.joints[J.pelvis].position.y);
    expect(f.joints[J.pelvis].position.z).toBe(-3); // camera origin: in front of the camera = −Z
    // a hand moved toward the sensor (smaller Kinect z) moves toward +Z (toward the camera)
    const closer = convert({ joints: { WristRight: { pos: [0.22, -0.03, 2.5] } } }).frame.joints[J.rightWrist].position;
    expect(closer.z).toBeGreaterThan(f.joints[J.rightWrist].position.z);
  });
});

describe("25 → 15 mapping", () => {
  it("covers every canonical joint and agrees with NTU_KINECT_V2_SOURCE_JOINTS (1-based)", () => {
    expect(Object.keys(NTU_TO_CANONICAL).sort()).toEqual([...CANONICAL_BODY_JOINTS].sort());
    for (const name of CANONICAL_BODY_JOINTS) {
      const s = NTU_TO_CANONICAL[name];
      const doc = NTU_KINECT_V2_SOURCE_JOINTS[name];
      const expected =
        s.kind === "joint"
          ? `${s.source} ${NTU_JOINT[s.source] + 1}`
          : `mean(${s.sources[0]} ${NTU_JOINT[s.sources[0]] + 1}, ${s.sources[1]} ${NTU_JOINT[s.sources[1]] + 1})`;
      expect(doc).toBe(expected);
    }
    expect([...NTU_JOINTS_USED].sort()).toEqual(
      ["AnkleLeft", "AnkleRight", "ElbowLeft", "ElbowRight", "Head", "HipLeft", "HipRight", "KneeLeft", "KneeRight", "ShoulderLeft", "ShoulderRight", "WristLeft", "WristRight"].sort(),
    );
  });

  it("every measured canonical joint is exactly the converted same-named Kinect joint", () => {
    const f = convert().frame;
    const direct: [keyof typeof J, NtuJointName][] = [
      ["head", "Head"], ["leftShoulder", "ShoulderLeft"], ["leftElbow", "ElbowLeft"], ["leftWrist", "WristLeft"],
      ["rightShoulder", "ShoulderRight"], ["rightElbow", "ElbowRight"], ["rightWrist", "WristRight"],
      ["leftHip", "HipLeft"], ["leftKnee", "KneeLeft"], ["leftAnkle", "AnkleLeft"],
      ["rightHip", "HipRight"], ["rightKnee", "KneeRight"], ["rightAnkle", "AnkleRight"],
    ];
    for (const [c, n] of direct) expect(f.joints[J[c]].position).toEqual(canon(n));
  });

  it("wrist is Kinect Wrist, never Hand / HandTip / Thumb", () => {
    const f = convert({ joints: { HandLeft: { pos: [-9, -9, 9] }, HandTipLeft: { pos: [-8, -8, 8] }, ThumbLeft: { pos: [-7, -7, 7] } } }).frame;
    expect(f.joints[J.leftWrist].position).toEqual(canon("WristLeft"));
  });

  it("pelvis = hip midpoint (not SpineBase); shoulderCenter = shoulder midpoint (not SpineShoulder / Neck)", () => {
    const f = convert({
      joints: { SpineBase: { pos: [5, 5, 5] }, SpineShoulder: { pos: [6, 6, 6] }, Neck: { pos: [7, 7, 7] }, HipLeft: { pos: [-0.1, 0.02, 3.1] } },
    }).frame;
    expect(f.joints[J.pelvis].position.x).toBeCloseTo((0.1 + -0.08) / 2, 12);
    expect(f.joints[J.pelvis].position.y).toBeCloseTo((0.02 + 0) / 2, 12);
    expect(f.joints[J.pelvis].position.z).toBeCloseTo(-(3.1 + 3) / 2, 12);
    expect(f.joints[J.shoulderCenter].position).toEqual({ x: 0, y: 0.45, z: -3 });
  });

  it("frame metadata: camera origin (translation 0, valid), timestamps on the 30 Hz grid", () => {
    const c = canonicalBodyFromNtuBody(oneBody(), 7, "S001C001P001R001A001");
    if (!c.ok) throw new Error();
    expect(c.frame.translation).toEqual({ position: { x: 0, y: 0, z: 0 }, confidence: 1, valid: true });
    expect(c.frame.sequenceId).toBe("S001C001P001R001A001");
    expect(c.frame.rejectedReason).toBeNull();
    for (const k of [0, 1, 7, 29, 30, 299]) expect(ntuFrameTimestampMs(k)).toBe(gridTimeMs(0, k, CANONICAL_RATE_HZ));
  });
});

describe("tracking-state policy", () => {
  it("Tracked → valid, confidence 1; Inferred → valid, confidence 0.75; NotTracked → invalid, 0", () => {
    expect(interpretNtuJoint(joint(0.1, 0.2, 3, 2))).toEqual({ kind: "tracked", point: { position: { x: -0.1, y: 0.2, z: -3 }, confidence: 1, valid: true } });
    expect(interpretNtuJoint(joint(0.1, 0.2, 3, 1))).toEqual({ kind: "inferred", point: { position: { x: -0.1, y: 0.2, z: -3 }, confidence: 0.75, valid: true } });
    expect(interpretNtuJoint(joint(0.1, 0.2, 3, 0))).toEqual({ kind: "notTracked", point: { position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false } });
  });

  it("Inferred confidence is strictly between the runtime reliability threshold and Tracked", () => {
    expect(NTU_JOINT_CONFIDENCE.inferred).toBeGreaterThan(RUNTIME_BODY_MIN_VISIBILITY);
    expect(NTU_JOINT_CONFIDENCE.inferred).toBeLessThan(NTU_JOINT_CONFIDENCE.tracked);
  });

  it("zero / impossible positions are invalid whatever the tracking state", () => {
    for (const ts of [0, 1, 2] as const) {
      expect(interpretNtuJoint(joint(0, 0, 0, ts)).point.valid).toBe(false);
      expect(interpretNtuJoint(joint(0.1, 0.2, -1, ts)).point.valid).toBe(false); // behind the sensor
      expect(interpretNtuJoint(joint(Number.NaN, 0.2, 3, ts)).point.valid).toBe(false);
    }
    expect(interpretNtuJoint(joint(0, 0, 0, 2)).kind).toBe("invalidPosition");
    // x = 0 or y = 0 alone is a legitimate position (on the optical axis / at sensor height)
    expect(interpretNtuJoint(joint(0, 0, 2.5, 2)).point).toEqual({ position: { x: 0, y: 0, z: -2.5 }, confidence: 1, valid: true });
  });

  it("derived joints: valid iff both sources valid, confidence = min", () => {
    const inferredHip = convert({ joints: { HipLeft: { ts: 1 } } });
    expect(inferredHip.frame.joints[J.pelvis]).toMatchObject({ valid: true, confidence: 0.75 });
    const lostHip = convert({ joints: { HipLeft: { ts: 0 } } });
    expect(lostHip.frame.joints[J.pelvis]).toEqual({ position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false });
    expect(lostHip.frame.joints[J.leftHip].valid).toBe(false);
    expect(lostHip.frame.joints[J.rightHip].valid).toBe(true); // no spatial filling, no knock-on
    const zeroShoulder = convert({ joints: { ShoulderRight: { pos: [0, 0, 0] } } });
    expect(zeroShoulder.frame.joints[J.shoulderCenter].valid).toBe(false);
    expect(zeroShoulder.jointCounts).toEqual({ tracked: 12, inferred: 0, notTracked: 0, invalidPosition: 1 });
  });

  it("a not-tracked BODY record is rejected explicitly (never a skeleton of zeros)", () => {
    expect(canonicalBodyFromNtuBody(oneBody({ bodyTs: 0 }), 0, "s")).toEqual({ ok: false, reason: "bodyNotTracked" });
  });

  it("no invalid joint carries source coordinates", () => {
    const f = convert({ joints: { ElbowLeft: { ts: 0, pos: [0.3, 0.3, 3] } } }).frame;
    expect(f.joints[J.leftElbow]).toEqual({ position: { x: 0, y: 0, z: 0 }, confidence: 0, valid: false });
  });
});

describe("Preprocessing V1 consumes the NTU policy as intended (validity only)", () => {
  const T = 6;
  const spec = { length: T, stride: 1 };
  const window = (frames: BodySpec[][]) => {
    const adapted = adaptNtuSequence(parse(frames));
    const w = buildBodyWindow(ntuCanonicalBodyFrames(adapted), 0, T - 1, spec);
    if (!w) throw new Error("no window");
    return w;
  };
  const maskAt = (w: ReturnType<typeof window>, t: number, j: number) => w.tensors.mask[t * 15 + j];

  it("Inferred joints are masked IN, NotTracked / zero joints masked OUT", () => {
    // right wrist NotTracked in frames 1–4 (valid neighbours 167 ms apart > the 150 ms gap rule);
    // left knee at (0,0,0) from frame 2 to the end (no extrapolation); left wrist Inferred throughout.
    const w = window(
      repeat(T, (i) => [
        {
          id: "1",
          joints: {
            WristLeft: { ts: 1 },
            ...(i >= 1 && i <= 4 ? { WristRight: { ts: 0 } } : {}),
            ...(i >= 2 ? { KneeLeft: { pos: [0, 0, 0], ts: 2 } } : {}),
          },
        } as BodySpec,
      ]),
    );
    expect(w.normalization.usable).toBe(true);
    for (let t = 0; t < T; t++) expect(maskAt(w, t, J.leftWrist)).toBe(1);
    expect(repeat(T, (t) => maskAt(w, t, J.rightWrist))).toEqual([1, 0, 0, 0, 0, 1]);
    expect(repeat(T, (t) => maskAt(w, t, J.leftKnee))).toEqual([1, 1, 0, 0, 0, 0]);
  });

  it("(existing Preprocessing V1 contract) a ONE-frame NotTracked gap is bridged by the resampler, not by the adapter", () => {
    const seq = repeat(T, (i) => [{ id: "1", joints: i === 2 ? { WristRight: { ts: 0 } } : {} } as BodySpec]);
    expect(adaptNtuSequence(parse(seq)).frames[2].body!.joints[J.rightWrist].valid).toBe(false); // adapter: missing
    expect(maskAt(window(seq), 2, J.rightWrist)).toBe(1); // resampler: 67 ms ≤ 150 ms gap → interpolated
  });

  it("tensors do not depend on the confidence value given to Inferred (confidence is metadata)", () => {
    const frames = repeat(T, (i) => [{ id: "1", joints: { WristLeft: { ts: i % 2 ? 1 : 2 }, ElbowLeft: { ts: 1 } } } as BodySpec]);
    const a = window(frames);
    const adapted = adaptNtuSequence(parse(frames));
    const bumped = ntuCanonicalBodyFrames(adapted).map((f) => ({ ...f, joints: f.joints.map((p) => ({ ...p, confidence: p.valid ? 1 : 0 })) }));
    const b = buildBodyWindow(bumped, 0, T - 1, spec)!;
    expect(Array.from(b.tensors.positions)).toEqual(Array.from(a.tensors.positions));
    expect(Array.from(b.tensors.mask)).toEqual(Array.from(a.tensors.mask));
    expect(Array.from(b.tensors.root)).toEqual(Array.from(a.tensors.root));
  });

  it("frames land exactly on the grid: resampling reproduces the source frames (no interpolation)", () => {
    const frames = repeat(T, (i) => [{ id: "1", offset: [0.01 * i, 0, 0] } as BodySpec]);
    const w = window(frames);
    expect(w.timestampsMs).toEqual(repeat(T, ntuFrameTimestampMs));
    // root x of frame i is (mean-centred) camera-space x of the shoulder centre; step = 0.01 m / scale, sign flipped
    const rx = repeat(T, (t) => w.tensors.root[t * 3]);
    const scale = w.normalization.scale;
    rx.slice(1).forEach((x, t) => expect(x - rx[t]).toBeCloseTo(-0.01 / scale, 5));
  });

  it("the canonical tensors are those of a correctly oriented body (left shoulder on +X after yaw)", () => {
    const w = window(repeat(T, () => [{ id: "1" }]));
    expect(w.normalization.yawEstimated).toBe(true);
    expect(w.tensors.positions[J.leftShoulder * 3]).toBeGreaterThan(0);
    expect(w.tensors.positions[J.head * 3 + 1]).toBeGreaterThan(0); // head above shoulder centre
    expect(w.tensors.positions[J.pelvis * 3 + 1]).toBeLessThan(0);
  });
});

describe("missingness is preserved, never fabricated", () => {
  it("frames without bodies / without the selected body / with a not-tracked body stay missing", () => {
    const seq = parse([...repeat(5, () => [{ id: "1" }]), [], [{ id: "1", bodyTs: 0 }], [{ id: "2", scale: [1.6, 0.2, 1] }], [{ id: "1" }]]);
    const a = adaptNtuSequence(seq);
    expect(a.status).toBe("selected");
    expect(a.frames.map((f) => f.rejectionReason)).toEqual([null, null, null, null, null, "noBody", "bodyNotTracked", "selectedBodyAbsent", null]);
    expect(a.frames.map((f) => f.body === null)).toEqual([false, false, false, false, false, true, true, true, false]);
    expect(a.frames.map((f) => f.frameIndex)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    const frames = ntuCanonicalBodyFrames(a);
    expect(frames).toHaveLength(9);
    for (const k of [5, 6, 7]) {
      expect(frames[k].joints.every((p) => !p.valid && p.position.x === 0 && p.position.y === 0 && p.position.z === 0)).toBe(true);
      expect(frames[k].translation.valid).toBe(false);
      expect(frames[k].timestampMs).toBe(ntuFrameTimestampMs(k));
    }
    expect(frames[7].rejectedReason).toBe("selectedBodyAbsent");
    expect(frames[8].joints[J.head].position).toEqual(canon("Head")); // not a copy of any previous frame
  });

  it("leading missing frames keep the sequence anchor at frame 0 (grid alignment)", () => {
    const a = adaptNtuSequence(parse([[], [], ...repeat(6, () => [{ id: "1" }])]));
    const frames = ntuCanonicalBodyFrames(a);
    expect(frames[0].timestampMs).toBe(0);
    const w = buildBodyWindow(frames, 0, 7, { length: 8, stride: 1 })!;
    expect(Array.from(w.tensors.mask.slice(0, 30)).every((m) => m === 0)).toBe(true); // frames 0–1 masked
    expect(w.tensors.mask[2 * 15 + J.head]).toBe(1);
  });

  it("no selected performer → no frames at all (the sequence is not adapted)", () => {
    const a = adaptNtuSequence(parse(repeat(3, () => [])));
    expect(a.status).toBe("noBody");
    expect(a.frames).toEqual([]);
  });
});
