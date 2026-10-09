/** Sequence-level, action-agnostic NTU performer selection. */
import { describe, expect, it } from "vitest";
import { buildNtuBodyTracks, ntuTrackFeatures } from "./ntuBodyTracks";
import { NTU_BODY_SELECTION, selectNtuPerformer } from "./ntuBodySelection";
import { adaptNtuSequence } from "./ntuAdapter";
import { parseNtuSkeleton } from "./ntuParser";
import { FILE, OBVIOUS_GHOST, SUBTLE_GHOST, ntuText, repeat, type BodySpec } from "./ntuBuilders";

const seq = (frames: BodySpec[][], file = FILE) => parseNtuSkeleton(ntuText(frames), file);
const select = (frames: BodySpec[][], file = FILE) => selectNtuPerformer(seq(frames, file));
const person = (id: string, extra: Omit<BodySpec, "id"> = {}): BodySpec => ({ id, ...extra });
const ghost = (id: string, g: Omit<BodySpec, "id"> = OBVIOUS_GHOST): BodySpec => ({ id, ...g });

describe("track features", () => {
  it("measures the synthetic person and ghosts as intended", () => {
    const [p, g, s] = buildNtuBodyTracks(seq(repeat(6, () => [person("1"), ghost("2"), ghost("3", SUBTLE_GHOST)]))).map(ntuTrackFeatures);
    expect(p.height).toBeCloseTo(1.46, 6);
    expect(p.width / p.height).toBeCloseTo(0.44 / 1.46, 6);
    expect(p.shoulderWidth).toBeCloseTo(0.32, 6);
    expect(p.uprightFraction).toBe(1);
    expect(g.height).toBeLessThan(NTU_BODY_SELECTION.MIN_HEIGHT_M);
    expect(s.height).toBeGreaterThan(NTU_BODY_SELECTION.MIN_HEIGHT_M);
    expect(s.width / s.height).toBeGreaterThan(NTU_BODY_SELECTION.PERSON_LIKE_MAX_ASPECT);
    expect(s.width / s.height).toBeLessThan(NTU_BODY_SELECTION.MAX_ASPECT);
  });
});

describe("selection", () => {
  it("single tracked body → selected (onlyCandidate)", () => {
    expect(select(repeat(6, () => [person("11")]))).toMatchObject({ status: "selected", bodyId: "11", basis: "onlyCandidate" });
  });

  it("real body vs obvious ghost (persisting the whole sequence) → the real body", () => {
    const s = select(repeat(8, () => [ghost("22"), person("11")]));
    expect(s).toMatchObject({ status: "selected", bodyId: "11", basis: "onlyCandidate" });
    expect(s.candidates.find((c) => c.features.bodyId === "22")!.rejectedBecause).toEqual(["tooShort", "tooWide"]);
  });

  it("real body vs size-plausible but not person-like ghost → the real body (onlyPersonLike)", () => {
    expect(select(repeat(8, () => [person("11"), ghost("22", SUBTLE_GHOST)]))).toMatchObject({ status: "selected", bodyId: "11", basis: "onlyPersonLike" });
  });

  it("does not pick the MORE-MOVING body: a jittering ghost loses to a still performer", () => {
    const frames = repeat(10, (i) => [person("11"), ghost("22", { ...SUBTLE_GHOST, offset: [1.2 + (i % 2) * 0.3, -0.3, 1.2 + (i % 2) * 0.3] })]);
    expect(select(frames)).toMatchObject({ status: "selected", bodyId: "11" });
  });

  it("two overlapping person-like bodies → ambiguous (never forced)", () => {
    const s = select(repeat(8, () => [person("11"), person("22", { offset: [0.8, 0, 0.2] })]));
    expect(s).toMatchObject({ status: "ambiguous", bodyId: null, ambiguity: "multiplePersonLikeBodies" });
  });

  it("two overlapping plausible but non-person-like bodies → ambiguous(noPersonLikeBody)", () => {
    expect(select(repeat(8, () => [ghost("11", SUBTLE_GHOST), ghost("22", { ...SUBTLE_GHOST, offset: [-1, -0.3, 1] })]))).toMatchObject({
      status: "ambiguous",
      ambiguity: "noPersonLikeBody",
    });
  });

  it("one person-like track replaced by another id (no overlap) → ambiguous(sequentialIdentities), identities not stitched", () => {
    expect(select([...repeat(6, () => [person("11")]), ...repeat(6, () => [person("22")])])).toMatchObject({
      status: "ambiguous",
      ambiguity: "sequentialIdentities",
    });
  });

  it("no bodies at all → noBody; only implausible bodies → noPlausibleBody", () => {
    expect(select(repeat(4, () => [])).status).toBe("noBody");
    expect(select(repeat(8, () => [ghost("22")])).status).toBe("noPlausibleBody");
  });

  it("transient extra body (< MIN_TRACKED_RECORDS) does not create ambiguity", () => {
    const frames = repeat(10, (i) => (i < NTU_BODY_SELECTION.MIN_TRACKED_RECORDS - 1 ? [person("11"), person("22", { offset: [0.8, 0, 0] })] : [person("11")]));
    expect(select(frames)).toMatchObject({ status: "selected", bodyId: "11" });
  });

  it("records with body trackingState 0 do not count toward a track", () => {
    const frames = repeat(8, (i) => [person("11", { bodyTs: i < 4 ? 0 : 2 })]);
    const s = select(frames);
    expect(s.candidates[0].features.trackedRecords).toBe(4);
    expect(s.status).toBe("noPlausibleBody");
  });

  it("is action-agnostic: the same bodies give the same decision for any action code", () => {
    const frames = repeat(8, () => [ghost("22", SUBTLE_GHOST), person("11")]);
    const decisions = ["A001", "A024", "A043", "A050", "A060"].map((a) => select(frames, `S001C001P001R001${a}.skeleton`));
    decisions.forEach((d) => expect(d).toEqual(decisions[0]));
  });
});

describe("continuity of the selected identity", () => {
  it("the selected body id is kept through temporary disappearance and reappearance; gaps stay missing", () => {
    const frames = [...repeat(4, () => [person("11"), ghost("22")]), [ghost("22")], [], ...repeat(4, () => [ghost("22"), person("11")])];
    const a = adaptNtuSequence(seq(frames));
    expect(a.selection.bodyId).toBe("11");
    expect(a.frames.map((f) => f.sourceBodyId)).toEqual(["11", "11", "11", "11", null, null, "11", "11", "11", "11"]);
    expect(a.frames.map((f) => f.rejectionReason)).toEqual([null, null, null, null, "selectedBodyAbsent", "noBody", null, null, null, null]);
  });

  it("never switches to another body when a different candidate temporarily looks better", () => {
    // performer 11 crouches (short) for two frames while person-like 22 is briefly present: 11 stays selected
    const frames = repeat(12, (i) =>
      i === 5 || i === 6 ? [person("11", { scale: [1, 0.4, 1] }), person("22", { offset: [0.9, 0, 0] })] : [person("11")],
    );
    const a = adaptNtuSequence(seq(frames));
    expect(a.selection.bodyId).toBe("11");
    expect(new Set(a.frames.map((f) => f.sourceBodyId))).toEqual(new Set(["11"]));
  });
});

describe("multi-person recordings", () => {
  it("two real people (any action code) → ambiguous single-performer selection; parsing is unaffected", () => {
    const s = seq(repeat(8, () => [person("11"), person("22", { offset: [0.9, 0, 0.3] })]), "S001C001P001R001A050.skeleton");
    expect(s.frames.every((f) => f.bodies.length === 2)).toBe(true);
    const a = adaptNtuSequence(s);
    expect(a.status).toBe("ambiguous");
    expect(a.frames).toEqual([]);
  });
});
