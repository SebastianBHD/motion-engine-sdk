/** Live buffer ≡ offline processing; session isolation; model sidecar compatibility. */
import { describe, expect, it } from "vitest";
import { canonicalBodyFromObservation } from "@/perception/adapters/runtimeBodyAdapter";
import { canonicalHandFromObservation } from "@/perception/adapters/runtimeHandAdapter";
import { CANONICAL_BODY_JOINTS } from "@/perception/canonical/canonicalBodySpec";
import { CANONICAL_HAND_JOINTS } from "@/perception/canonical/canonicalHandSpec";
import { checkModelCompatibility, type ModelSidecar } from "@/perception/compatibility";
import { CanonicalObservationBuffer } from "@/perception/adapters/CanonicalObservationBuffer";
import { lastGridIndexAtOrBefore } from "@/perception/temporal/grid";
import { buildBodyWindow, buildHandWindow } from "@/perception/windows";
import { MotionPipeline } from "@/motion/MotionPipeline";
import type { MotionObservation } from "@/motion/types";
import { rawBody, rawFrame, rawHand } from "../fixtures/raw";

/** A realistic irregular runtime stream (18–26 Hz) with a waving left elbow and a right hand that drops out. */
function stream(sessionId: string, t0: number, n: number): MotionObservation[] {
  const p = new MotionPipeline();
  let t = t0;
  return Array.from({ length: n }, (_, i) => {
    t += [38, 45, 52, 41, 55][i % 5];
    const body = rawBody({ leftElbow: { x: 0.22 + 0.1 * Math.sin(i / 3), y: 0.22, z: 0 } });
    const hands = i % 7 === 3 ? [] : [rawHand("right")];
    return p.step(rawFrame(t, { sessionId, frameIndex: i, body, hands })).observation;
  });
}

const spec = { length: 12, stride: 2 };

describe("CanonicalObservationBuffer", () => {
  it("latest windows equal an offline pass over the whole session (despite pruning)", () => {
    const obs = stream("S", 5000, 120); // ≈ 5.5 s, more than the 2 s retention below
    const buffer = new CanonicalObservationBuffer(2000);
    obs.forEach((o) => buffer.push(o));
    const end = buffer.latestEndIndex();
    expect(end).toBe(lastGridIndexAtOrBefore(obs[0].timestamp, obs[obs.length - 1].timestamp));

    const live = buffer.bodyWindow(spec)!;
    const offline = buildBodyWindow(obs.map(canonicalBodyFromObservation), obs[0].timestamp, end, spec)!;
    expect(live.timestampsMs).toEqual(offline.timestampsMs);
    expect(Array.from(live.tensors.positions)).toEqual(Array.from(offline.tensors.positions));
    expect(Array.from(live.tensors.mask)).toEqual(Array.from(offline.tensors.mask));
    expect(Array.from(live.tensors.root)).toEqual(Array.from(offline.tensors.root));
    expect(live.fill).toBe(1);

    const liveHand = buffer.handWindow("right", spec, live)!;
    const offHand = buildHandWindow(obs.map((o) => canonicalHandFromObservation(o, "right")), "right", obs[0].timestamp, end, spec, offline)!;
    expect(Array.from(liveHand.tensors.local)).toEqual(Array.from(offHand.tensors.local));
    expect(Array.from(liveHand.tensors.wrist)).toEqual(Array.from(offHand.tensors.wrist));
    expect(Array.from(liveHand.tensors.wristMask)).toEqual(Array.from(offHand.tensors.wristMask));
    expect(buffer.handWindow("left", spec, live)!.fill).toBe(0);
  });

  it("a new session clears history: nothing crosses the boundary, history restarts", () => {
    const buffer = new CanonicalObservationBuffer();
    stream("A", 0, 60).forEach((o) => buffer.push(o));
    expect(buffer.bodyWindow(spec)).not.toBeNull();
    const b = stream("B", 10_000, 5);
    b.forEach((o) => buffer.push(o));
    expect(buffer.session).toMatchObject({ sequenceId: "B", anchorMs: b[0].timestamp });
    expect(buffer.bodyWindow(spec)).toBeNull(); // insufficient history in session B
    expect(buffer.latest().body!.sequenceId).toBe("B");
  });

  it("refuses windows longer than its retention can reproduce exactly", () => {
    const buffer = new CanonicalObservationBuffer(1000);
    expect(() => buffer.bodyWindow({ length: 30, stride: 2 })).toThrow(/retention/);
  });
});

describe("model sidecar compatibility", () => {
  const good: ModelSidecar = {
    modelId: "example",
    modelVersion: "0.0.0",
    task: "bodyWindow",
    bodySchemaVersion: 1,
    preprocessingVersion: 1,
    canonicalRateHz: 30,
    modelStride: 2,
    windowLength: 30,
    bodyJointOrder: [...CANONICAL_BODY_JOINTS],
    inputs: {
      positions: { shape: ["B", 30, 15, 3], dtype: "float32" },
      mask: { shape: ["B", 30, 15], dtype: "float32" },
      root: { shape: ["B", 30, 3], dtype: "float32" },
      rootMask: { shape: ["B", 30], dtype: "float32" },
    },
    outputLabels: ["a", "b"],
  };

  it("accepts a matching sidecar", () => {
    expect(checkModelCompatibility(good)).toEqual({ compatible: true, problems: [] });
  });

  it("rejects version, rate, joint-order and shape mismatches", () => {
    const bad = checkModelCompatibility({
      ...good,
      preprocessingVersion: 2,
      canonicalRateHz: 25,
      bodyJointOrder: [...CANONICAL_BODY_JOINTS].reverse(),
      inputs: { ...good.inputs, positions: { shape: ["B", 30, 17, 3], dtype: "float32" } },
    });
    expect(bad.compatible).toBe(false);
    expect(bad.problems).toHaveLength(4);
  });

  it("hand window models need the hand AND body schema (body-relative wrist)", () => {
    const hand: ModelSidecar = {
      ...good,
      task: "handWindow",
      handSchemaVersion: 1,
      handJointOrder: [...CANONICAL_HAND_JOINTS],
      inputs: {
        local: { shape: ["B", 30, 21, 3], dtype: "float32" },
        orientation: { shape: ["B", 30, 6], dtype: "float32" },
        handMask: { shape: ["B", 30], dtype: "float32" },
        wrist: { shape: ["B", 30, 3], dtype: "float32" },
        wristMask: { shape: ["B", 30], dtype: "float32" },
      },
    };
    expect(checkModelCompatibility(hand).compatible).toBe(true);
    expect(checkModelCompatibility({ ...hand, bodySchemaVersion: undefined }).compatible).toBe(false);
  });
});
