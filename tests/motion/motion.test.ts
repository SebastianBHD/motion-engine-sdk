import { describe, expect, it } from "vitest";
import { distance } from "@/math/vec3";
import { rawBody, rawFrame, rawHand } from "../fixtures/raw";
import { MotionNormalizer } from "@/motion/normalization/MotionNormalizer";
import { OneEuroFilter } from "@/motion/smoothing/OneEuroFilter";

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
