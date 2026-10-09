/**
 * MotionObservation contract: pre-smoothing, complete hand geometry + metadata,
 * step identity — and MotionFrame remains the (unchanged) puppet branch.
 */
import { describe, expect, it } from "vitest";
import { distance, sub } from "@/math/vec3";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { handJointList } from "@/motion/topology";
import { HAND_KEYPOINT_NAMES } from "@/tracking/types/keypoints";
import { TrackingDiagnostics } from "@/runtime/TrackingDiagnostics";
import { newSessionId } from "@/runtime/TrackingRuntime";
import { rawBody, rawFrame, rawHand } from "../fixtures/raw";

describe("MotionObservation", () => {
  it("is emitted alongside MotionFrame and is NOT smoothed (the frame is)", () => {
    const p = new MotionPipeline();
    let last!: ReturnType<MotionPipeline["step"]>;
    // Jittering left elbow: the observation must follow it exactly, the smoothed frame must not.
    for (let i = 0; i < 20; i++) {
      const jitter = i % 2 ? 0.03 : -0.03;
      last = p.step(rawFrame(i * 33, { body: rawBody({ leftElbow: { x: 0.22 + jitter, y: 0.22, z: 0 } }) }));
    }
    expect(last.observation.body!.leftElbow.position.x).toBeCloseTo(0.22 + 0.03);
    expect(Math.abs(last.frame.body.leftElbow.position.x - 0.22)).toBeLessThan(0.02);
  });

  it("has no hold/fade: a missing body/hand is null in the observation while the frame holds it", () => {
    const p = new MotionPipeline();
    p.step(rawFrame(0, { hands: [rawHand("left")] }));
    const { observation, frame } = p.step(rawFrame(33, { body: null, hands: [] }));
    expect(observation.body).toBeNull();
    expect(observation.leftHand).toBeNull();
    expect(frame.leftHand).not.toBeNull(); // puppet continuity (hold) unchanged
    expect(frame.tracking.state).toBe("partial");
  });

  it("preserves all 21 hand landmarks with the tracker's exact 3D shape (translation only)", () => {
    const raw = rawHand("right");
    const obs = new MotionPipeline().step(rawFrame(0, { hands: [raw] })).observation;
    const hand = obs.rightHand!;
    const joints = handJointList(hand);
    expect(joints).toHaveLength(21);
    const offset = sub(hand.wrist.position, raw.keypoints.wrist.world);
    HAND_KEYPOINT_NAMES.forEach((name, i) => {
      const expected = raw.keypoints[name].world;
      expect(distance(sub(joints[i].position, offset), expected)).toBeCloseTo(0, 10);
    });
  });

  it("carries hand metadata (side, detection, quality, track, anchor) without inventing confidence", () => {
    const raw = rawHand("left");
    const obs = new MotionPipeline().step(rawFrame(0, { hands: [raw] })).observation;
    const meta = obs.leftHand!.meta;
    expect(meta.side).toBe("left");
    expect(meta.detection).toEqual(raw.detection);
    expect(meta.detection.landmarkConfidenceAvailable).toBe(false);
    expect(meta.quality).toEqual(raw.quality);
    expect(meta.track).toEqual(raw.track);
    expect(meta.anchor).toBe("imageProjected");
  });

  it("reports how the hand was anchored when no body scale is available", () => {
    const p = new MotionPipeline();
    const noBody = p.step(rawFrame(0, { body: null, hands: [rawHand("left")] })).observation;
    expect(noBody.leftHand!.meta.anchor).toBe("neutralWrist");
    p.step(rawFrame(33, { hands: [rawHand("left")] }));
    const later = p.step(rawFrame(66, { body: null, hands: [rawHand("left")] })).observation;
    expect(later.leftHand!.meta.anchor).toBe("lastReliableWrist");
  });

  it("carries step identity (timestamp, frameIndex, sessionId) and diagnostics", () => {
    const diagnostics = { captureMs: 0.1, poseMs: 10, handMs: 8, totalMs: 18.2, sharedImage: true };
    const obs = new MotionPipeline().step({ ...rawFrame(500, { frameIndex: 15, sessionId: "abc" }), diagnostics }).observation;
    expect([obs.timestamp, obs.frameIndex, obs.sessionId]).toEqual([500, 15, "abc"]);
    expect(obs.diagnostics).toEqual(diagnostics);
  });

  it("is plain serializable data", () => {
    const obs = new MotionPipeline().step(rawFrame(0, { hands: [rawHand("left"), rawHand("right")] })).observation;
    expect(JSON.parse(JSON.stringify(obs))).toEqual(obs);
  });

  it("session ids are unique", () => {
    const ids = new Set(Array.from({ length: 50 }, () => newSessionId(1234)));
    expect(ids.size).toBe(50);
  });
});

describe("puppet branch after a hand side correction", () => {
  it("drops the held copy on the old side immediately (no gesture shown on both arms)", () => {
    const p = new MotionPipeline();
    const asSide = (side: "left" | "right") => ({ ...rawHand(side), track: { trackId: 7, sideMethod: "body" as const, trackAgeFrames: 3, sideSwitched: false } });
    for (let i = 0; i < 3; i++) p.step(rawFrame(i * 33, { hands: [asSide("right")] }));
    const { frame } = p.step(rawFrame(99, { hands: [{ ...asSide("left"), track: { ...asSide("left").track, sideSwitched: true } }] }));
    expect(frame.leftHand).not.toBeNull();
    expect(frame.rightHand).toBeNull(); // previously held for hold+fade (~1.25 s)
  });

  it("a different physical hand disappearing is still held normally", () => {
    const p = new MotionPipeline();
    p.step(rawFrame(0, { hands: [rawHand("left"), rawHand("right")] })); // track ids 1 and 2
    const { frame } = p.step(rawFrame(33, { hands: [rawHand("left")] }));
    expect(frame.rightHand).not.toBeNull();
  });
});

describe("TrackingDiagnostics", () => {
  it("counts per session and resets when the session changes", () => {
    const d = new TrackingDiagnostics();
    const p = new MotionPipeline();
    const switched = { ...rawHand("left"), track: { trackId: 1, sideMethod: "classifier" as const, trackAgeFrames: 5, sideSwitched: true } };
    for (let i = 0; i < 10; i++) {
      d.record(p.step(rawFrame(i * 33, { sessionId: "a", frameIndex: i, hands: i < 5 ? [switched] : [] })).observation, i * 33);
    }
    const snap = d.snapshot(330);
    expect(snap.sessionId).toBe("a");
    expect(snap.frames).toBe(10);
    expect(snap.hands.left.presentRatio).toBeCloseTo(0.5);
    expect(snap.hands.left.sideSwitches).toBe(5);
    expect(snap.bodyValidRatio).toBe(1);
    d.record(p.step(rawFrame(400, { sessionId: "b", frameIndex: 0 })).observation, 400);
    expect(d.snapshot(400)).toMatchObject({ sessionId: "b", frames: 1, hands: { left: { sideSwitches: 0 } } });
  });
});
