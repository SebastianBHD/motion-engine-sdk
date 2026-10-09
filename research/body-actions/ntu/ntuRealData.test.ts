/**
 * parse → select → adapt on REAL NTU RGB+D 60 data: the committed minimal excerpts.
 * The full-dataset pass was research/body-actions/ntu/validate-adapter.ts, not a unit test.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { BODY_JOINT_INDEX as J } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame } from "@/perception/canonical/types";
import { adaptNtuSequence, ntuCanonicalBodyFrames } from "./ntuAdapter";
import { NTU_JOINT } from "./ntuJoints";
import { parseNtuSkeleton } from "./ntuParser";

const EXCERPTS = path.join(__dirname, "../fixtures/ntu-excerpts");
const load = (dir: string, stem: string) => adaptNtuSequence(parseNtuSkeleton(readFileSync(path.join(dir, `${stem}.skeleton`), "latin1"), stem));

function expectSane(frames: CanonicalBodyFrame[]) {
  for (const f of frames) {
    for (const p of [...f.joints, f.translation]) {
      expect(Number.isFinite(p.position.x) && Number.isFinite(p.position.y) && Number.isFinite(p.position.z)).toBe(true);
      expect(Number.isFinite(p.confidence)).toBe(true);
      if (!p.valid) expect([p.position.x, p.position.y, p.position.z, p.confidence]).toEqual([0, 0, 0, 0]);
    }
    const valid = f.joints.filter((p) => p.valid);
    for (const p of valid) expect(p.position.z).toBeLessThan(0); // in front of the camera
  }
}

describe("real excerpts", () => {
  it("one body with Inferred joints: selected, Inferred kept valid, sane geometry", () => {
    const a = load(EXCERPTS, "S001C001P001R001A001");
    expect(a.selection).toMatchObject({ status: "selected", basis: "onlyCandidate" });
    const frames = ntuCanonicalBodyFrames(a);
    expectSane(frames);
    expect(a.frames[0].diagnostics.jointCounts!.inferred).toBeGreaterThan(0); // left elbow/wrist inferred in this excerpt
    expect(frames.every((f) => f.joints.every((p) => p.valid))).toBe(true);
    const raw = parseNtuSkeleton(readFileSync(path.join(EXCERPTS, "S001C001P001R001A001.skeleton"), "latin1"), "S001C001P001R001A001");
    frames.forEach((f, i) => {
      expect(f.joints[J.head].position.y).toBeGreaterThan(f.joints[J.pelvis].position.y);
      expect(f.joints[J.leftShoulder].position.x).toBeGreaterThan(f.joints[J.rightShoulder].position.x);
      const wristState = raw.frames[i].bodies[0].joints[NTU_JOINT.WristLeft].trackingState;
      expect(f.joints[J.leftWrist].confidence).toBe(wristState === 1 ? 0.75 : 1);
    });
  });

  it("body trackingState 0 frame stays missing; its (0,0,0) joints never reach canonical data", () => {
    const a = load(EXCERPTS, "S002C002P012R001A042");
    expect(a.status).toBe("selected");
    expect(a.frames[8]).toMatchObject({ body: null, rejectionReason: "bodyNotTracked" });
    expect(a.frames.filter((f) => f.body === null).map((f) => f.frameIndex)).toContain(8);
    expectSane(ntuCanonicalBodyFrames(a));
  });

  it("frames without bodies stay missing with their original indices", () => {
    const a = load(EXCERPTS, "S001C003P004R002A009");
    expect(a.frames.map((f) => f.rejectionReason)).toEqual([null, null, null, null, null, null, "noBody", "noBody", "noBody"]);
    expect(a.frames.map((f) => f.frameIndex)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it("real persistent Kinect ghost (S001 P002): the person-like performer is selected, not the ghost", () => {
    const a = load(EXCERPTS, "S001C001P002R001A031");
    expect(a.selection).toMatchObject({ status: "selected", basis: "onlyPersonLike" });
    const [chosen] = a.selection.candidates.filter((c) => c.features.bodyId === a.selection.bodyId);
    const other = a.selection.candidates.find((c) => c.features.bodyId !== a.selection.bodyId)!;
    expect(chosen.features.height).toBeGreaterThan(1.1);
    expect(other.personLike).toBe(false);
    expect(other.features.height).toBeLessThan(0.7);
    expectSane(ntuCanonicalBodyFrames(a));
  });

  it("real two-person interaction → ambiguous, not collapsed into one body", () => {
    const a = load(EXCERPTS, "S001C001P001R001A050");
    expect(a.selection).toMatchObject({ status: "ambiguous", ambiguity: "multiplePersonLikeBodies" });
    expect(a.selection.candidates).toHaveLength(2);
    expect(a.frames).toEqual([]);
  });
});
