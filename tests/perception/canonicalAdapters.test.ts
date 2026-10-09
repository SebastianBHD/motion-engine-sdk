/**
 * CanonicalBody / CanonicalHand V1 specs and the runtime adapters
 * (MotionObservation → canonical), driven through the REAL MotionPipeline.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  BODY_JOINT_INDEX,
  CANONICAL_BODY_JOINTS,
  CANONICAL_BODY_JOINT_COUNT,
  CANONICAL_BODY_PARENTS,
  NTU_KINECT_V2_SOURCE_JOINTS,
} from "@/perception/canonical/canonicalBodySpec";
import {
  CANONICAL_HAND_JOINTS,
  CANONICAL_HAND_JOINT_COUNT,
  CANONICAL_HAND_PARENTS,
  HAND_JOINT_INDEX,
} from "@/perception/canonical/canonicalHandSpec";
import { canonicalBodyFromObservation } from "@/perception/adapters/runtimeBodyAdapter";
import { canonicalHandFromObservation } from "@/perception/adapters/runtimeHandAdapter";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { MotionNormalizer } from "@/motion/normalization/MotionNormalizer";
import type { MotionObservation } from "@/motion/types";
import { HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import { HandSideTracker } from "@/tracking/HandSideTracker";
import type { RawTrackingFrame } from "@/tracking/types/RawTrackingFrame";
import { rawBody, rawFrame, rawHand } from "../fixtures/raw";

const observe = (raw: RawTrackingFrame): MotionObservation => new MotionPipeline().step(raw).observation;
const J = BODY_JOINT_INDEX;

describe("CanonicalBody V1 spec", () => {
  it("has exactly 15 joints in the frozen order", () => {
    expect(CANONICAL_BODY_JOINTS).toEqual([
      "pelvis", "shoulderCenter", "head",
      "leftShoulder", "leftElbow", "leftWrist",
      "rightShoulder", "rightElbow", "rightWrist",
      "leftHip", "leftKnee", "leftAnkle",
      "rightHip", "rightKnee", "rightAnkle",
    ]);
    expect(CANONICAL_BODY_JOINT_COUNT).toBe(15);
  });

  it("explicit index table matches the order; parents form a tree rooted at pelvis", () => {
    CANONICAL_BODY_JOINTS.forEach((name, i) => expect(BODY_JOINT_INDEX[name]).toBe(i));
    expect(CANONICAL_BODY_PARENTS).toHaveLength(15);
    expect(CANONICAL_BODY_PARENTS.filter((p) => p === -1)).toEqual([-1]);
    CANONICAL_BODY_PARENTS.forEach((p, i) => expect(p).toBeLessThan(i)); // topological order
    expect(CANONICAL_BODY_PARENTS[J.head]).toBe(J.shoulderCenter);
    expect(CANONICAL_BODY_PARENTS[J.leftHip]).toBe(J.pelvis);
  });

  it("documents a future NTU source for every canonical joint", () => {
    expect(Object.keys(NTU_KINECT_V2_SOURCE_JOINTS).sort()).toEqual([...CANONICAL_BODY_JOINTS].sort());
  });
});

describe("CanonicalHand V1 spec", () => {
  it("has exactly 21 joints: wrist, then thumb CMC→tip, then index/middle/ring/pinky MCP→tip", () => {
    expect(CANONICAL_HAND_JOINT_COUNT).toBe(21);
    expect(CANONICAL_HAND_JOINTS).toEqual([
      "wrist",
      "thumbCmc", "thumbMcp", "thumbIp", "thumbTip",
      "indexMcp", "indexPip", "indexDip", "indexTip",
      "middleMcp", "middlePip", "middleDip", "middleTip",
      "ringMcp", "ringPip", "ringDip", "ringTip",
      "pinkyMcp", "pinkyPip", "pinkyDip", "pinkyTip",
    ]);
    CANONICAL_HAND_JOINTS.forEach((name, i) => expect(HAND_JOINT_INDEX[name]).toBe(i));
    CANONICAL_HAND_PARENTS.forEach((p, i) => expect(p).toBeLessThan(i));
  });
});

describe("RuntimeBodyAdapter", () => {
  it("copies measured joints, derives pelvis/shoulderCenter/head, keeps timing + session", () => {
    const obs = observe(rawFrame(123, { sessionId: "S1" }));
    const c = canonicalBodyFromObservation(obs);
    const b = obs.body!;
    expect([c.timestampMs, c.sequenceId]).toEqual([123, "S1"]);
    expect(c.joints).toHaveLength(15);
    expect(c.joints[J.leftElbow].position).toEqual(b.leftElbow.position);
    expect(c.joints[J.rightAnkle].position).toEqual(b.rightAnkle.position);
    const mid = (a: { x: number; y: number; z: number }, d: { x: number; y: number; z: number }) => ({
      x: (a.x + d.x) / 2, y: (a.y + d.y) / 2, z: (a.z + d.z) / 2,
    });
    expect(c.joints[J.pelvis].position).toEqual(mid(b.leftHip.position, b.rightHip.position));
    expect(c.joints[J.shoulderCenter].position).toEqual(mid(b.leftShoulder.position, b.rightShoulder.position));
    expect(c.joints[J.head].position).toEqual(mid(b.leftEar.position, b.rightEar.position));
    expect(c.joints.every((j) => j.valid)).toBe(true);
    expect(c.rejectedReason).toBeNull();
  });

  it("validity = visibility ≥ 0.5; derived joints need ALL their sources", () => {
    const body = rawBody();
    body.keypoints.leftKnee.confidence = 0.3;
    body.keypoints.rightEar.confidence = 0.2;
    body.keypoints.leftHip.confidence = 0.4;
    const c = canonicalBodyFromObservation(observe(rawFrame(0, { body })));
    expect(c.joints[J.leftKnee].valid).toBe(false);
    expect(c.joints[J.leftKnee].confidence).toBeCloseTo(0.3);
    expect(c.joints[J.head].valid).toBe(false); // one ear missing
    expect(c.joints[J.leftHip].valid).toBe(false);
    expect(c.joints[J.pelvis].valid).toBe(false); // one hip missing
    expect(c.joints[J.shoulderCenter].valid).toBe(true);
    expect(c.joints[J.rightKnee].valid).toBe(true);
  });

  it("upper-body framing: legs unreliable → only legs/pelvis invalid", () => {
    const body = rawBody();
    for (const n of ["leftHip", "rightHip", "leftKnee", "rightKnee", "leftAnkle", "rightAnkle"] as const) {
      body.keypoints[n].confidence = 0.05;
    }
    const c = canonicalBodyFromObservation(observe(rawFrame(0, { body })));
    const invalid = CANONICAL_BODY_JOINTS.filter((_, i) => !c.joints[i].valid);
    expect(invalid).toEqual(["pelvis", "leftHip", "leftKnee", "leftAnkle", "rightHip", "rightKnee", "rightAnkle"]);
    expect(c.translation.valid).toBe(false); // root confidence = min(hips, shoulders)
  });

  it("translation = RootMotion (absolute hip midpoint), valid only when root confidence ≥ 0.5", () => {
    const obs = observe(rawFrame(0));
    const c = canonicalBodyFromObservation(obs);
    expect(obs.root).not.toBeNull();
    expect(c.translation.position).toEqual(obs.root!.position);
    expect(c.translation.valid).toBe(true);
    const low = canonicalBodyFromObservation({ ...obs, root: { ...obs.root!, confidence: 0.2 } });
    expect(low.translation.valid).toBe(false);
  });

  it("no body → all joints and translation invalid (never a placeholder pose)", () => {
    const c = canonicalBodyFromObservation(observe(rawFrame(0, { body: null })));
    expect(c.joints.some((j) => j.valid)).toBe(false);
    expect(c.translation.valid).toBe(false);
    expect(c.rejectedReason).toBe("noBody");
  });

  it("does not read MotionFrame hold/fade: a vanished body is invalid even while the puppet holds it", () => {
    const p = new MotionPipeline();
    p.step(rawFrame(0));
    const { observation, frame } = p.step(rawFrame(33, { body: null }));
    expect(frame.body.leftElbow.confidence).toBeGreaterThan(0); // puppet hold
    expect(canonicalBodyFromObservation(observation).joints.some((j) => j.valid)).toBe(false);
  });

  it.each(["thumb_up", "pointing_up", "victory"])(
    "REAL hand-only capture %s: hallucinated body (visibility ≈ 1) is rejected by the tracker gate",
    (name) => {
      const raw: RawTrackingFrame = JSON.parse(
        readFileSync(path.join(__dirname, "../fixtures/tracker-frames", `hand-only-${name}.raw.json`), "utf8"),
      );
      const tracker = new HandSideTracker();
      const hands = tracker.assign(raw.hands, raw.body, raw.timestamp, raw.image);
      const obs = new MotionNormalizer().normalize({ ...raw, hands, handAssignment: tracker.lastDiagnostics });
      expect(obs.body!.leftShoulder.confidence).toBeGreaterThan(0.9); // visibility alone would accept it
      const c = canonicalBodyFromObservation(obs);
      expect(c.joints.some((j) => j.valid)).toBe(false);
      expect(c.translation.valid).toBe(false);
      expect(["bodyTooSmall", "shouldersInsideHand", "handTooLargeForBody"]).toContain(c.rejectedReason);
      // …and the hand keeps its shape but loses its (hallucinated) body placement.
      const side = hands[0].side;
      const h = canonicalHandFromObservation(obs, side);
      expect(h.joints).toHaveLength(21);
      expect(h.placedInBodyFrame).toBe(false);
    },
  );
});

describe("RuntimeHandAdapter", () => {
  it("maps all 21 landmarks BY NAME into canonical order, keeps side + track", () => {
    const raw = rawHand("left");
    const obs = observe(rawFrame(0, { hands: [raw] }));
    const h = canonicalHandFromObservation(obs, "left");
    expect(h.side).toBe("left");
    expect(h.valid).toBe(true);
    expect(h.trackId).toBe(raw.track.trackId);
    // Observation translation = anchor − raw wrist; the shape must be the raw shape exactly.
    const off = { x: h.joints![0].x - raw.keypoints.wrist.world.x, y: h.joints![0].y - raw.keypoints.wrist.world.y, z: h.joints![0].z - raw.keypoints.wrist.world.z };
    CANONICAL_HAND_JOINTS.forEach((name, i) => {
      expect(HAND_KEYPOINT_NAMES[i]).toBe(name); // tracker vocabulary happens to share the names
      const w = raw.keypoints[name].world;
      expect(h.joints![i].x - off.x).toBeCloseTo(w.x, 12);
      expect(h.joints![i].y - off.y).toBeCloseTo(w.y, 12);
      expect(h.joints![i].z - off.z).toBeCloseTo(w.z, 12);
    });
    expect(canonicalHandFromObservation(obs, "right")).toMatchObject({ valid: false, joints: null, placedInBodyFrame: false });
  });

  it("placedInBodyFrame only for real anchors (imageProjected / bodyWrist)", () => {
    const p = new MotionPipeline();
    const noBody = p.step(rawFrame(0, { body: null, hands: [rawHand("right")] })).observation;
    expect(noBody.rightHand!.meta.anchor).toBe("neutralWrist");
    expect(canonicalHandFromObservation(noBody, "right").placedInBodyFrame).toBe(false);
    const withBody = p.step(rawFrame(33, { hands: [rawHand("right")] })).observation;
    expect(withBody.rightHand!.meta.anchor).toBe("imageProjected");
    expect(canonicalHandFromObservation(withBody, "right").placedInBodyFrame).toBe(true);
    const remembered = p.step(rawFrame(66, { body: null, hands: [rawHand("right")] })).observation;
    expect(remembered.rightHand!.meta.anchor).toBe("lastReliableWrist");
    expect(canonicalHandFromObservation(remembered, "right")).toMatchObject({ valid: true, placedInBodyFrame: false });
  });

  it("hand validity follows the tracker's quality verdict (no per-landmark confidence invented)", () => {
    const obs = observe(rawFrame(0, { hands: [rawHand("right")] }));
    const bad: MotionObservation = {
      ...obs,
      rightHand: { ...obs.rightHand!, meta: { ...obs.rightHand!.meta, quality: { ...obs.rightHand!.meta.quality, valid: false } } },
    };
    expect(canonicalHandFromObservation(bad, "right").valid).toBe(false);
    expect(canonicalHandFromObservation(bad, "right").joints).toHaveLength(21); // still inspectable
  });
});
