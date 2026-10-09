import { describe, expect, it } from "vitest";
import { distance, isFiniteVec3 } from "@/math/vec3";
import { rawBody, rawFrame, rawHand } from "../fixtures/raw";
import { MotionPipeline } from "@/motion/MotionPipeline";
import { MotionNormalizer } from "@/motion/normalization/MotionNormalizer";
import { fadeFactor, MotionSmoother, smoothingParamsFromAmount } from "@/motion/smoothing/MotionSmoother";
import { OneEuroFilter } from "@/motion/smoothing/OneEuroFilter";
import { parseMotionFrame, serializeMotionFrame, MotionFrameParseError } from "@/motion/serialization";
import { handJointList } from "@/motion/topology";
import { BODY_JOINT_NAMES, type MotionFrame } from "@/motion/types";

describe("MotionNormalizer", () => {
  it("re-origins the body at the pelvis regardless of tracker origin", () => {
    const n = new MotionNormalizer();
    const obs = n.normalize(rawFrame(0, { body: rawBody({}, { x: 3, y: -1, z: 5 }) }));
    expect(obs.body!.pelvis.position).toEqual({ x: 0, y: 0, z: 0 });
    expect(obs.body!.leftShoulder.position.x).toBeCloseTo(0.18);
    expect(obs.body!.leftShoulder.position.y).toBeCloseTo(0.5);
  });

  it("derives axial joints between pelvis and shoulders", () => {
    const body = new MotionNormalizer().normalize(rawFrame(0)).body!;
    expect(body.neck.position.y).toBeCloseTo(0.5);
    expect(body.spine.position.y).toBeGreaterThan(0);
    expect(body.chest.position.y).toBeGreaterThan(body.spine.position.y);
    expect(body.head.position.y).toBeGreaterThan(body.neck.position.y);
  });

  it("anchors each hand's wrist on the matching body wrist, keeping its shape", () => {
    const n = new MotionNormalizer();
    const raw = rawHand("left");
    const obs = n.normalize(rawFrame(0, { hands: [raw, rawHand("right")] }));
    expect(distance(obs.leftHand!.wrist.position, obs.body!.leftWrist.position)).toBeCloseTo(0);
    expect(distance(obs.rightHand!.wrist.position, obs.body!.rightWrist.position)).toBeCloseTo(0);
    const rawLen = distance(raw.keypoints.wrist.world, raw.keypoints.middleTip.world);
    expect(distance(obs.leftHand!.wrist.position, obs.leftHand!.middle.tip.position)).toBeCloseTo(rawLen);
  });

  it("keeps anatomical sides: a raw left hand becomes leftHand", () => {
    const obs = new MotionNormalizer().normalize(rawFrame(0, { hands: [rawHand("left")] }));
    expect(obs.leftHand).not.toBeNull();
    expect(obs.rightHand).toBeNull();
  });

  it("estimates an approximate root in front of the camera", () => {
    const obs = new MotionNormalizer().normalize(rawFrame(0));
    expect(obs.root).not.toBeNull();
    expect(obs.root!.position.z).toBeLessThan(0); // subject is at −Z from the camera
  });
});

describe("OneEuroFilter", () => {
  it("reduces jitter on a static signal", () => {
    const f = new OneEuroFilter({ minCutoff: 1, beta: 0, dCutoff: 1 });
    let seed = 7;
    const noise = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.02;
    let rawVar = 0, filteredVar = 0;
    for (let i = 0; i < 300; i++) {
      const n = noise();
      const y = f.filter(1 + n, i / 30);
      if (i > 30) {
        rawVar += n * n;
        filteredVar += (y - 1) ** 2;
      }
    }
    expect(filteredVar).toBeLessThan(rawVar * 0.25);
  });

  it("follows fast motion with limited lag when beta > 0", () => {
    const f = new OneEuroFilter({ minCutoff: 1, beta: 5, dCutoff: 1 });
    let y = 0;
    for (let i = 0; i <= 15; i++) y = f.filter(i * 0.1, i / 30); // 3 m/s ramp for 0.5 s
    expect(1.5 - y).toBeLessThan(0.15);
  });

  it("ignores non-finite input", () => {
    const f = new OneEuroFilter({ minCutoff: 1, beta: 0, dCutoff: 1 });
    f.filter(2, 0);
    expect(f.filter(NaN, 0.1)).toBe(2);
  });
});

describe("MotionSmoother — tracking loss", () => {
  const params = smoothingParamsFromAmount(0.5);

  it("reports TRACKING while observed", () => {
    const s = new MotionSmoother(params);
    const n = new MotionNormalizer();
    expect(s.process(n.normalize(rawFrame(0))).tracking.state).toBe("tracking");
  });

  it("holds the pose briefly, then fades confidence to zero and reports LOST", () => {
    const s = new MotionSmoother(params, { holdMs: 250, fadeMs: 1000 });
    const n = new MotionNormalizer();
    const seen = s.process(n.normalize(rawFrame(0)));
    const held = s.process(n.normalize(rawFrame(100, { body: null })));
    expect(held.tracking.state).toBe("partial");
    expect(held.body.leftShoulder).toEqual(seen.body.leftShoulder);

    const fading = s.process(n.normalize(rawFrame(750, { body: null })));
    expect(fading.tracking.state).toBe("lost");
    expect(fading.body.leftShoulder.confidence).toBeCloseTo(seen.body.leftShoulder.confidence * 0.5);
    expect(fading.body.leftShoulder.position).toEqual(seen.body.leftShoulder.position);

    const gone = s.process(n.normalize(rawFrame(2000, { body: null })));
    expect(gone.tracking.bodyConfidence).toBe(0);
    for (const name of BODY_JOINT_NAMES) expect(isFiniteVec3(gone.body[name].position)).toBe(true);
  });

  it("drops a hand after hold + fade without affecting the body", () => {
    const s = new MotionSmoother(params, { holdMs: 200, fadeMs: 300 });
    const n = new MotionNormalizer();
    expect(s.process(n.normalize(rawFrame(0, { hands: [rawHand("left")] }))).leftHand).not.toBeNull();
    const held = s.process(n.normalize(rawFrame(100)));
    expect(held.leftHand).not.toBeNull();
    expect(held.tracking.state).toBe("tracking");
    expect(s.process(n.normalize(rawFrame(600))).leftHand).toBeNull();
  });

  it("starts with a neutral, zero-confidence pose before anything is seen", () => {
    const f = new MotionSmoother(params).process({ timestamp: 0, frameIndex: 0, sessionId: "s", body: null, root: null, leftHand: null, rightHand: null });
    expect(f.tracking.state).toBe("lost");
    expect(f.tracking.bodyAgeMs).toBe(-1);
    expect(BODY_JOINT_NAMES.every((j) => f.body[j].confidence === 0)).toBe(true);
  });

  it("fadeFactor is 1 during hold and 0 after fade", () => {
    expect(fadeFactor(100, 250, 1000)).toBe(1);
    expect(fadeFactor(750, 250, 1000)).toBeCloseTo(0.5);
    expect(fadeFactor(5000, 250, 1000)).toBe(0);
    expect(fadeFactor(Infinity, 250, 1000)).toBe(0);
  });

  it("keeps the smoothed hand attached to the smoothed wrist", () => {
    const p = new MotionPipeline();
    let f: MotionFrame | null = null;
    for (let i = 0; i < 10; i++) f = p.process(rawFrame(i * 33, { hands: [rawHand("right")] }));
    expect(distance(f!.rightHand!.wrist.position, f!.body.rightWrist.position)).toBeCloseTo(0);
    expect(handJointList(f!.rightHand!).every((j) => isFiniteVec3(j.position))).toBe(true);
  });
});

describe("MotionFrame serialization", () => {
  const frame = new MotionPipeline().process(rawFrame(1234.5, { hands: [rawHand("left")] }));

  it("round-trips through JSON", () => {
    expect(parseMotionFrame(serializeMotionFrame(frame))).toEqual(frame);
  });

  it("is plain data (structuredClone-able, no class instances)", () => {
    expect(structuredClone(frame)).toEqual(frame);
    expect(JSON.parse(JSON.stringify(frame))).toEqual(frame);
  });

  it("supports reduced precision", () => {
    const json = serializeMotionFrame(frame, { precision: 3 });
    expect(json).not.toMatch(/\d\.\d{4,}/);
    expect(parseMotionFrame(json).leftHand).not.toBeNull();
  });

  it("rejects invalid documents", () => {
    expect(() => parseMotionFrame("{}")).toThrow(MotionFrameParseError);
    const broken = JSON.parse(serializeMotionFrame(frame));
    delete broken.body.leftElbow;
    expect(() => parseMotionFrame(JSON.stringify(broken))).toThrow(/leftElbow/);
  });
});
