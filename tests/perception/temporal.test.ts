/** Timestamp-based grid, sequence hygiene, resampling rules and windows. */
import { describe, expect, it } from "vitest";
import { BODY_JOINT_INDEX } from "@/perception/canonical/canonicalBodySpec";
import { MAX_INTERPOLATION_GAP_MS } from "@/perception/constants";
import { gridTimeMs, lastGridIndexAtOrBefore } from "@/perception/temporal/grid";
import { findBracket, resampleBodyFrames, resampleHandFrames } from "@/perception/temporal/resampler";
import { prepareSequence, splitBySequence } from "@/perception/temporal/sequence";
import { modelRateHz, windowDurationMs, windowGridIndices, windowSpanMs } from "@/perception/temporal/windowing";
import { buildBodyWindow } from "@/perception/windows";
import { bodyFrame, handFrame, rightHandLocal } from "./builders";

const LW = BODY_JOINT_INDEX.leftWrist;

/** Body whose left wrist x moves linearly: x = 0.001 · t(ms). */
const moving = (t: number, o: Parameters<typeof bodyFrame>[1] = {}) =>
  bodyFrame(t, { ...o, pose: { leftWrist: { x: 0.001 * t, y: 0, z: 0 } } });

describe("canonical grid", () => {
  it("grid time is anchor + k·1000/30 (float64, exactly that expression)", () => {
    expect(gridTimeMs(0, 3)).toBe(100);
    expect(gridTimeMs(500.25, 7)).toBe(500.25 + 7000 / 30);
  });

  it("lastGridIndexAtOrBefore is exact on grid points despite float rounding", () => {
    for (const anchor of [0, 1000.1, 123456.789]) {
      for (let k = 0; k < 200; k++) {
        const t = gridTimeMs(anchor, k);
        expect(lastGridIndexAtOrBefore(anchor, t)).toBe(k);
        expect(lastGridIndexAtOrBefore(anchor, t - 1e-6)).toBe(k - 1);
      }
    }
    expect(lastGridIndexAtOrBefore(10, 9)).toBe(-1);
  });
});

describe("prepareSequence / splitBySequence", () => {
  it("sorts by time, drops non-finite timestamps, keeps the LAST duplicate", () => {
    const a = handFrame(20, { trackId: 1 });
    const b = handFrame(10, { trackId: 2 });
    const c = handFrame(20, { trackId: 3 });
    const d = handFrame(Number.NaN, { trackId: 4 });
    expect(prepareSequence([a, b, c, d]).map((f) => f.trackId)).toEqual([2, 3]);
  });

  it("refuses mixed sequences (session boundaries must be split first)", () => {
    expect(() => prepareSequence([bodyFrame(0, { sequenceId: "A" }), bodyFrame(33, { sequenceId: "B" })])).toThrow(/mixed/);
    const groups = splitBySequence([bodyFrame(0, { sequenceId: "B" }), bodyFrame(0, { sequenceId: "A" }), bodyFrame(33, { sequenceId: "B" })]);
    expect([...groups.keys()]).toEqual(["B", "A"]);
    expect(groups.get("B")!.map((f) => f.timestampMs)).toEqual([0, 33]);
  });

  it("buildBodyWindow cannot mix sessions", () => {
    const frames = [bodyFrame(0, { sequenceId: "A" }), bodyFrame(40, { sequenceId: "B" })];
    expect(() => buildBodyWindow(frames, 0, 1, { length: 2, stride: 1 })).toThrow(/mixed/);
  });
});

describe("findBracket", () => {
  const times = [0, 40, 90, 130, 400];
  const all = () => true;
  it("copies a sample exactly on the grid time (α = 0, i0 = i1)", () => {
    expect(findBracket(times, all, 90, 150)).toEqual({ i0: 2, i1: 2, alpha: 0 });
  });
  it("interpolates between neighbours", () => {
    expect(findBracket(times, all, 60, 150)).toEqual({ i0: 1, i1: 2, alpha: 0.4 });
  });
  it("skips invalid samples, gap measured between the VALID brackets", () => {
    expect(findBracket(times, (i) => i !== 2, 90, 150)).toEqual({ i0: 1, i1: 3, alpha: 50 / 90 });
  });
  it("never extrapolates and never bridges gaps > max", () => {
    expect(findBracket(times, all, -1, 150)).toBeNull();
    expect(findBracket(times, all, 401, 150)).toBeNull();
    expect(findBracket(times, all, 200, 150)).toBeNull(); // 130 → 400
  });
  it("gap test is inclusive", () => {
    expect(findBracket([0, 150], all, 75, 150)).not.toBeNull();
    expect(findBracket([0, 150.001], all, 75, 150)).toBeNull();
  });
});

describe("resampling", () => {
  it("irregular timestamps (runtime 18–26 Hz): linear motion is reproduced exactly on the 30 Hz grid", () => {
    const ts = [0, 47, 91, 139, 178, 231, 270, 318, 362, 401];
    const grid = Array.from({ length: 13 }, (_, k) => gridTimeMs(0, k));
    const out = resampleBodyFrames(prepareSequence(ts.map((t) => moving(t))), grid);
    out.forEach((f, k) => {
      expect(f.timestampMs).toBe(grid[k]);
      expect(f.joints[LW].valid).toBe(true);
      expect(f.joints[LW].position.x).toBeCloseTo(0.001 * grid[k], 12);
    });
  });

  it("missing beginning / end: no extrapolation outside the observed span", () => {
    const frames = prepareSequence([moving(50), moving(80), moving(110)]);
    const out = resampleBodyFrames(frames, [0, 33.3, 66.7, 100, 133.3]);
    expect(out.map((f) => f.joints[LW].valid)).toEqual([false, false, true, true, false]);
  });

  it("short dropout (≤ 150 ms between valid samples) is bridged; a longer one is masked", () => {
    const short = [moving(0), moving(40, { invalid: ["leftWrist"] }), moving(80, { invalid: ["leftWrist"] }), moving(140)];
    const out = resampleBodyFrames(prepareSequence(short), [70]);
    expect(out[0].joints[LW]).toMatchObject({ valid: true });
    expect(out[0].joints[LW].position.x).toBeCloseTo(0.07, 12);
    const long = [moving(0), moving(100, { invalid: ["leftWrist"] }), moving(200)];
    const outLong = resampleBodyFrames(prepareSequence(long), [50, 100, 150]);
    expect(outLong.map((f) => f.joints[LW].valid)).toEqual([false, false, false]);
    expect(outLong.every((f) => f.joints[LW].position.x === 0 && f.joints[LW].confidence === 0)).toBe(true);
    expect(MAX_INTERPOLATION_GAP_MS).toBe(150);
  });

  it("joints are independent channels; translation is its own channel", () => {
    const frames = prepareSequence([
      bodyFrame(0),
      bodyFrame(100, { invalid: ["leftKnee"], translation: null }),
      bodyFrame(220),
    ]);
    const out = resampleBodyFrames(frames, [150])[0];
    expect(out.joints[BODY_JOINT_INDEX.leftKnee].valid).toBe(false); // 0 → 220
    expect(out.joints[BODY_JOINT_INDEX.rightKnee].valid).toBe(true); // 100 → 220
    expect(out.translation.valid).toBe(false); // 0 → 220
  });

  it("hands: whole-hand validity; never interpolates between two different tracks", () => {
    const j = rightHandLocal();
    const frames = prepareSequence([handFrame(0, { joints: j, trackId: 1 }), handFrame(60, { joints: j, trackId: 2 })]);
    expect(resampleHandFrames(frames, [30], "right")[0]).toMatchObject({ valid: false, joints: null });
    const same = prepareSequence([handFrame(0, { joints: j, trackId: 1 }), handFrame(60, { joints: j, trackId: 1, placed: false })]);
    const r = resampleHandFrames(same, [30, 60], "right");
    expect(r[0]).toMatchObject({ valid: true, trackId: 1, placedInBodyFrame: false }); // both brackets must be placed
    expect(r[1]).toMatchObject({ valid: true, placedInBodyFrame: false });
    expect(r[0].joints).toHaveLength(21);
  });

  it("is deterministic and independent of input order", () => {
    const ts = [0, 47, 91, 139, 178, 231];
    const frames = ts.map((t) => moving(t));
    const grid = [10, 50, 100, 150, 200];
    const a = resampleBodyFrames(prepareSequence(frames), grid);
    const b = resampleBodyFrames(prepareSequence([...frames].reverse()), grid);
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
  });
});

describe("windowing", () => {
  it("indices, stride, span and effective rate", () => {
    expect(windowGridIndices(10, { length: 4, stride: 2 })).toEqual([4, 6, 8, 10]);
    expect(windowGridIndices(5, { length: 4, stride: 2 })).toBeNull(); // insufficient history
    expect(windowGridIndices(6, { length: 4, stride: 2 })).toEqual([0, 2, 4, 6]);
    const spec = { length: 30, stride: 2 };
    expect(modelRateHz(spec)).toBe(15);
    expect(windowDurationMs(spec)).toBe(2000);
    expect(windowSpanMs(spec)).toBeCloseTo(1933.333, 3);
    expect(() => windowGridIndices(10, { length: 0, stride: 1 })).toThrow();
    expect(() => windowGridIndices(10, { length: 3, stride: 1.5 })).toThrow();
  });

  it("a window samples the grid at its own stride with exact timestamps", () => {
    const frames = Array.from({ length: 40 }, (_, i) => bodyFrame(1000 + (i * 1000) / 30));
    const w = buildBodyWindow(frames, 1000, 20, { length: 6, stride: 3 })!;
    expect(w.gridIndices).toEqual([5, 8, 11, 14, 17, 20]);
    expect(w.timestampsMs).toEqual(w.gridIndices.map((k) => gridTimeMs(1000, k)));
    expect(w.tensors.positions).toHaveLength(6 * 15 * 3);
    expect(w.tensors.mask).toHaveLength(6 * 15);
    expect(w.fill).toBe(1);
  });
});
