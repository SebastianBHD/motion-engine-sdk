import { describe, expect, it } from "vitest";
import { candidate, IMAGE } from "../fixtures/hands";
import { HAND_QUALITY, assessHandQuality } from "@/tracking/handQuality";
import type { HandKeypointName } from "@/tracking/types/keypoints";
import type { RawHand } from "@/tracking/types/RawTrackingFrame";

const baseHand = () => candidate({ x: 0.5, y: 0.6 }).keypoints;
const clone = (k: RawHand["keypoints"]) => structuredClone(k);

/** Bends every finger segment toward the palm by rotating it about the lateral axis (a fist-like shape). */
function curled(k: RawHand["keypoints"]): RawHand["keypoints"] {
  const out = clone(k);
  const chains: HandKeypointName[][] = [
    ["indexMcp", "indexPip", "indexDip", "indexTip"],
    ["middleMcp", "middlePip", "middleDip", "middleTip"],
    ["ringMcp", "ringPip", "ringDip", "ringTip"],
    ["pinkyMcp", "pinkyPip", "pinkyDip", "pinkyTip"],
  ];
  for (const chain of chains) {
    const mcp = out[chain[0]].world;
    // Fold the finger back over the palm: tip ends near the MCP, in front of the palm.
    out[chain[1]].world = { x: mcp.x, y: mcp.y - 0.02, z: mcp.z + 0.03 };
    out[chain[2]].world = { x: mcp.x, y: mcp.y - 0.04, z: mcp.z + 0.02 };
    out[chain[3]].world = { x: mcp.x, y: mcp.y - 0.04, z: mcp.z };
  }
  return out;
}

describe("hand quality", () => {
  it("a normal finite hand is valid", () => {
    const q = assessHandQuality(baseHand(), IMAGE);
    expect(q).toMatchObject({ finite: true, geometryOk: true, truncated: false, tooSmall: false, valid: true, issues: [] });
    expect(q.palmScale).toBeGreaterThan(HAND_QUALITY.MIN_PALM_SCALE_M);
    expect(q.imageSize).toBeGreaterThan(HAND_QUALITY.MIN_IMAGE_SIZE);
  });

  it("degenerate palm (MCPs collapsed onto the wrist) is invalid", () => {
    const k = clone(baseHand());
    for (const n of ["indexMcp", "middleMcp", "ringMcp", "pinkyMcp"] as const) k[n].world = { ...k.wrist.world };
    const q = assessHandQuality(k, IMAGE);
    expect(q.geometryOk).toBe(false);
    expect(q.valid).toBe(false);
    expect(q.issues).toContain("palmScaleOutOfRange");
  });

  it("laterally collapsed palm (index MCP ≈ pinky MCP) is invalid", () => {
    const k = clone(baseHand());
    k.pinkyMcp.world = { ...k.indexMcp.world };
    expect(assessHandQuality(k, IMAGE).issues).toContain("palmCollapsed");
  });

  it("implausibly long finger segment is invalid", () => {
    const k = clone(baseHand());
    k.indexTip.world = { x: k.indexTip.world.x, y: k.indexTip.world.y - 1, z: k.indexTip.world.z };
    const q = assessHandQuality(k, IMAGE);
    expect(q.issues).toContain("segmentImplausible");
    expect(q.valid).toBe(false);
  });

  it("fingertips outside the image: truncated but still valid; palm outside: severely truncated", () => {
    const k = clone(baseHand());
    k.indexTip.image = { x: 0.5, y: -0.02 };
    const q = assessHandQuality(k, IMAGE);
    expect(q).toMatchObject({ truncated: true, severelyTruncated: false, outsideCount: 1, valid: true });
    k.wrist.image = { x: 1.05, y: 0.6 };
    const q2 = assessHandQuality(k, IMAGE);
    expect(q2.severelyTruncated).toBe(true);
    expect(q2.valid).toBe(false);
  });

  it("a very small hand in the image is flagged tooSmall and invalid", () => {
    const k = clone(baseHand());
    const c = k.wrist.image;
    for (const n of Object.keys(k) as HandKeypointName[]) {
      k[n].image = { x: c.x + (k[n].image.x - c.x) * 0.05, y: c.y + (k[n].image.y - c.y) * 0.05 };
    }
    const q = assessHandQuality(k, IMAGE);
    expect(q.tooSmall).toBe(true);
    expect(q.valid).toBe(false);
  });

  it("a non-finite landmark makes the hand invalid", () => {
    const k = clone(baseHand());
    k.ringTip.world = { x: NaN, y: 0, z: 0 };
    const q = assessHandQuality(k, IMAGE);
    expect(q.finite).toBe(false);
    expect(q.valid).toBe(false);
    expect(q.issues).toContain("nonFinite");
  });

  it("does not depend on the hand shape: open hand and curled (fist-like) hand are both valid", () => {
    const open = assessHandQuality(baseHand(), IMAGE);
    const fist = assessHandQuality(curled(baseHand()), IMAGE);
    expect(open.valid).toBe(true);
    expect(fist.valid).toBe(true);
    expect(fist.palmScale).toBeCloseTo(open.palmScale); // palm scale ignores finger articulation
  });

  it("is deterministic", () => {
    expect(assessHandQuality(baseHand(), IMAGE)).toEqual(assessHandQuality(baseHand(), IMAGE));
  });
});
