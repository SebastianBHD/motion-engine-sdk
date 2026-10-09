import { describe, expect, it } from "vitest";
import { imageToViewport } from "@/output/viewport";
import { bodyWithWrists, candidate, IMAGE, setBodyHand } from "../fixtures/hands";
import { HAND_SIDE_TRACKING, HandSideTracker } from "@/tracking/HandSideTracker";

const DT = 33;
const run = (tracker: HandSideTracker, frames: Parameters<HandSideTracker["assign"]>[0][], body = null, t0 = 0) =>
  frames.map((cands, i) => tracker.assign(cands, body, t0 + i * DT, IMAGE));

describe("HandSideTracker — single hand", () => {
  it("keeps a stable LEFT hand (image right, classifier agrees)", () => {
    const out = run(new HandSideTracker(), Array.from({ length: 20 }, () => [candidate({ x: 0.7, y: 0.5 }, "left")]));
    expect(out.every((f) => f[0].side === "left")).toBe(true);
    expect(out[19][0].track.trackAgeFrames).toBe(20);
    expect(new Set(out.map((f) => f[0].track.trackId)).size).toBe(1);
  });

  it("keeps a stable RIGHT hand", () => {
    const out = run(new HandSideTracker(), Array.from({ length: 20 }, () => [candidate({ x: 0.3, y: 0.5 }, "right")]));
    expect(out.every((f) => f[0].side === "right")).toBe(true);
  });

  it(`a temporary handedness misclassification (< ${HAND_SIDE_TRACKING.SWITCH_FRAMES} frames) does not flip the side`, () => {
    const t = new HandSideTracker();
    const good = candidate({ x: 0.7, y: 0.5 }, "left", 0.95);
    const bad = candidate({ x: 0.7, y: 0.5 }, "right", 0.95);
    const frames = [good, good, good, bad, bad, good, good].map((c) => [c]);
    const out = run(t, frames);
    expect(out.map((f) => f[0].side)).toEqual(Array(7).fill("left"));
    expect(out[3][0].track.sideMethod).toBe("track");
    expect(out.some((f) => f[0].track.sideSwitched)).toBe(false);
  });

  it("persistent contradicting evidence switches the side after SWITCH_FRAMES frames", () => {
    const t = new HandSideTracker();
    const frames = [
      ...Array(3).fill([candidate({ x: 0.6, y: 0.5 }, "left", 0.95)]),
      ...Array(HAND_SIDE_TRACKING.SWITCH_FRAMES).fill([candidate({ x: 0.6, y: 0.5 }, "right", 0.95)]),
    ];
    const out = run(t, frames);
    expect(out.at(-2)![0].side).toBe("left");
    expect(out.at(-1)![0].side).toBe("right");
    expect(out.at(-1)![0].track.sideSwitched).toBe(true);
  });

  it("reliable body-wrist evidence overrides a weak/wrong handedness label for a new hand", () => {
    const body = bodyWithWrists({ x: 0.7, y: 0.5 }, { x: 0.3, y: 0.5 });
    const out = new HandSideTracker().assign([candidate({ x: 0.69, y: 0.5 }, "right", 0.6)], body, 0, IMAGE);
    expect(out[0].side).toBe("left");
    expect(out[0].track.sideMethod).toBe("body");
  });

  it("unreliable body wrists are ignored (falls back to the classifier)", () => {
    const body = bodyWithWrists({ x: 0.7, y: 0.5 }, { x: 0.3, y: 0.5 }, 0.2);
    const out = new HandSideTracker().assign([candidate({ x: 0.69, y: 0.5 }, "right", 0.9)], body, 0, IMAGE);
    expect(out[0].side).toBe("right");
    expect(out[0].track.sideMethod).toBe("classifier");
  });

  it("with no evidence at all, uses the unmirrored image side (subject's left = image right)", () => {
    const t = new HandSideTracker();
    expect(t.assign([candidate({ x: 0.8, y: 0.5 })], null, 0, IMAGE)[0]).toMatchObject({ side: "left" });
    t.reset();
    expect(t.assign([candidate({ x: 0.2, y: 0.5 })], null, 0, IMAGE)[0]).toMatchObject({ side: "right" });
  });
});

describe("HandSideTracker — two hands", () => {
  it("assigns two hands jointly to different sides", () => {
    const out = new HandSideTracker().assign(
      [candidate({ x: 0.3, y: 0.5 }, "left", 0.55), candidate({ x: 0.7, y: 0.5 }, "left", 0.9)],
      null,
      0,
      IMAGE,
    );
    expect(out.map((h) => h.side).sort()).toEqual(["left", "right"]);
    expect(out.find((h) => h.side === "left")!.keypoints.wrist.image.x).toBeCloseTo(0.7);
    expect(out.find((h) => h.side === "right")!.track.sideMethod).toBe("conflict");
  });

  it("crossing hands keep their anatomical sides (body wrists cross with them)", () => {
    const t = new HandSideTracker();
    const steps = 12;
    for (let i = 0; i <= steps; i++) {
      const u = i / steps; // left hand moves from image x 0.7 → 0.3, right hand 0.3 → 0.7
      const lx = 0.7 - 0.4 * u;
      const rx = 0.3 + 0.4 * u;
      const body = bodyWithWrists({ x: lx, y: 0.5 }, { x: rx, y: 0.55 });
      // Labels are unreliable while crossing (both say "right").
      const out = t.assign([candidate({ x: lx, y: 0.5 }, "right", 0.6), candidate({ x: rx, y: 0.55 }, "right", 0.6)], body, i * DT, IMAGE);
      const left = out.find((h) => h.side === "left")!;
      expect(left.keypoints.wrist.image.x).toBeCloseTo(lx);
    }
  });

  it("one hand disappears briefly and returns with the same track and side", () => {
    const t = new HandSideTracker();
    const L = candidate({ x: 0.7, y: 0.5 }, "left");
    const R = candidate({ x: 0.3, y: 0.5 }, "right");
    const first = t.assign([L, R], null, 0, IMAGE);
    const leftId = first.find((h) => h.side === "left")!.track.trackId;
    t.assign([R], null, 100, IMAGE);
    t.assign([R], null, 200, IMAGE);
    // Returns (≤ timeout) with a WRONG label: continuity keeps it left.
    const back = t.assign([candidate({ x: 0.71, y: 0.5 }, "right", 0.7), R], null, 300, IMAGE);
    const left = back.find((h) => h.side === "left")!;
    expect(left.track.trackId).toBe(leftId);
    expect(left.track.trackAgeFrames).toBe(2);
  });
});

describe("HandSideTracker — timeout and reset", () => {
  it(`forgets a track after ${HAND_SIDE_TRACKING.TRACK_TIMEOUT_MS} ms without observations`, () => {
    const t = new HandSideTracker();
    const a = t.assign([candidate({ x: 0.7, y: 0.5 }, "left")], null, 0, IMAGE)[0];
    const b = t.assign([candidate({ x: 0.7, y: 0.5 }, "left")], null, HAND_SIDE_TRACKING.TRACK_TIMEOUT_MS + 50, IMAGE)[0];
    expect(b.track.trackId).not.toBe(a.track.trackId);
    expect(b.track.trackAgeFrames).toBe(1);
  });

  it("reset() starts over (session boundary)", () => {
    const t = new HandSideTracker();
    const a = t.assign([candidate({ x: 0.7, y: 0.5 }, "left")], null, 0, IMAGE)[0];
    t.reset();
    const b = t.assign([candidate({ x: 0.7, y: 0.5 }, "left")], null, 33, IMAGE)[0];
    expect(b.track.trackId).not.toBe(a.track.trackId);
    expect(b.track.trackAgeFrames).toBe(1);
  });

  it("is deterministic for the same input sequence", () => {
    const seq = Array.from({ length: 10 }, (_, i) => [candidate({ x: 0.5 + 0.02 * i, y: 0.5 }, i % 3 ? "left" : "right", 0.7)]);
    const a = run(new HandSideTracker(), seq).map((f) => f[0].side + f[0].track.sideMethod);
    const b = run(new HandSideTracker(), seq).map((f) => f[0].side + f[0].track.sideMethod);
    expect(a).toEqual(b);
  });
});

describe("presentation mirroring is presentation-only", () => {
  it("mirroring changes drawn pixels, never the anatomical side", () => {
    const hand = new HandSideTracker().assign([candidate({ x: 0.75, y: 0.5 }, "left")], null, 0, IMAGE)[0];
    const view = { width: 1280, height: 720, sourceWidth: 1280, sourceHeight: 720, fit: "fill" as const };
    const plain = imageToViewport(hand.keypoints.wrist.image, { ...view, mirrored: false });
    const mirrored = imageToViewport(hand.keypoints.wrist.image, { ...view, mirrored: true });
    expect(plain.x).toBeCloseTo(0.75 * 1280);
    expect(mirrored.x).toBeCloseTo(0.25 * 1280);
    expect(mirrored.y).toBeCloseTo(plain.y);
    expect(hand.side).toBe("left"); // the side tracker has no mirror input at all
  });
});

describe("HandSideTracker — one arm out of view (user-reported case)", () => {
  // Left arm raised doing a gesture (wrist visibility 0.98); right arm lowered /
  // out of frame (visibility 0.21). The detected hand sits at the LEFT wrist.
  const bodyOneArm = () => {
    const b = bodyWithWrists({ x: 0.62, y: 0.3 }, { x: 0.35, y: 0.95 }, 0.98);
    const r = { x: 0.35, y: 0.95 };
    return setBodyHand(b, "right", { wrist: r, index: r, pinky: r, thumb: r }, 0.21);
  };

  it("uses the single reliable body wrist: a hand at the left wrist is LEFT even if the classifier says right", () => {
    const out = new HandSideTracker().assign([candidate({ x: 0.61, y: 0.31 }, "right", 0.9)], bodyOneArm(), 0, IMAGE);
    expect(out[0].side).toBe("left");
    expect(out[0].track.sideMethod).toBe("body");
  });

  it("a hand far from the only reliable wrist is assigned to the OTHER side", () => {
    const out = new HandSideTracker().assign([candidate({ x: 0.3, y: 0.7 }, "left", 0.6)], bodyOneArm(), 0, IMAGE);
    expect(out[0].side).toBe("right");
  });

  it("a track that started on the wrong side is corrected by body evidence within SWITCH_FRAMES", () => {
    const t = new HandSideTracker();
    // No body yet: wrong classifier label creates a RIGHT track.
    t.assign([candidate({ x: 0.61, y: 0.31 }, "right", 0.9)], null, 0, IMAGE);
    const sides = Array.from({ length: HAND_SIDE_TRACKING.SWITCH_FRAMES }, (_, i) =>
      t.assign([candidate({ x: 0.61, y: 0.31 }, "right", 0.9)], bodyOneArm(), (i + 1) * DT, IMAGE)[0],
    );
    expect(sides.at(-1)!.side).toBe("left");
    expect(sides.at(-1)!.track.sideSwitched).toBe(true);
  });
});

describe("HandSideTracker — close to the camera (user screenshot geometry)", () => {
  // Unmirrored image. The user's LEFT hand is huge (fingers up, ~0.55 of the image
  // height), wrist at (0.9, 0.75). The pose model's left wrist lands ~0.3 image
  // heights away from the hand model's wrist, but its knuckles are inside the palm.
  // Right arm low with an unreliable wrist. MediaPipe's classifier says "right".
  const body = () => {
    const b = bodyWithWrists({ x: 0.75, y: 0.55 }, { x: 0.28, y: 0.97 });
    const r = { x: 0.28, y: 0.97 };
    setBodyHand(b, "right", { wrist: r, index: r, pinky: r, thumb: r }, 0.3);
    return setBodyHand(b, "left", { wrist: { x: 0.75, y: 0.55 }, index: { x: 0.86, y: 0.52 }, pinky: { x: 0.93, y: 0.55 } }, 0.97);
  };
  const bigLeftHand = (score = 0.95) => candidate({ x: 0.9, y: 0.75 }, "right", score, { scale: 3, fingersUp: true });

  it("assigns LEFT immediately for a new hand", () => {
    const out = new HandSideTracker().assign([bigLeftHand()], body(), 0, IMAGE)[0];
    expect(out.side).toBe("left");
    expect(out.track.sideMethod).toBe("body");
  });

  it("corrects an existing wrong RIGHT track within SWITCH_FRAMES frames", () => {
    const t = new HandSideTracker();
    // 100 frames without a usable body: the (wrong) classifier builds a RIGHT track.
    for (let i = 0; i < 100; i++) t.assign([bigLeftHand()], null, i * DT, IMAGE);
    let last = t.assign([bigLeftHand()], body(), 100 * DT, IMAGE)[0];
    for (let i = 1; i < HAND_SIDE_TRACKING.SWITCH_FRAMES; i++) last = t.assign([bigLeftHand()], body(), (100 + i) * DT, IMAGE)[0];
    expect(last.side).toBe("left");
  });

  it("with BOTH body wrists reliable (right one far away) it is also LEFT", () => {
    const b = body();
    const r = { x: 0.28, y: 0.97 };
    setBodyHand(b, "right", { wrist: r, index: r, pinky: r, thumb: r }, 0.9);
    expect(new HandSideTracker().assign([bigLeftHand()], b, 0, IMAGE)[0].side).toBe("left");
  });
});
