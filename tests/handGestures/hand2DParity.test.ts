/**
 * Golden fixtures of the hand-gesture 2D static contract (tests/fixtures/hand-r1-features-v<HAND_GESTURE_FEATURES_VERSION>/).
 *
 * Each case stores a CanonicalHand2DFrame INPUT (joints as [x, y], image-normalized) and the EXPECTED
 * validity, slot assignment and float32 feature vector, computed by this implementation FROM THE
 * SERIALIZED INPUT. The test fails if the current code differs from the committed files by one bit.
 * Regenerate only together with a HAND_2D_* / HAND_GESTURE_FEATURES version bump (or for new cases):
 *   ML_FIXTURES_UPDATE=1 npx vitest run tests/handGestures/hand2DParity.test.ts
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Vec2 } from "@/math/types";
import { canonicalHand2D, canonicalHand2DFrame, HAND_2D, type CanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2D";
import { mirrorCanonicalHand2DFrame, scaleCanonicalHand2DFrame } from "@/perception/canonical/canonicalHand2DTransforms";
import { CANONICAL_HAND_JOINTS } from "@/perception/canonical/canonicalHandSpec";
import { buildHandGestureStaticFeatures, HAND_GESTURE_FEATURE_LAYOUT, HAND_GESTURE_FEATURE_NAMES } from "@/perception/handGestures/model/hand2DFeatures";
import { HAND_GESTURE_2D_CONTRACT_VERSIONS, HAND_GESTURE_FEATURES_VERSION } from "@/perception/versions";
import { imageHand } from "./hand2DBuilders";

const DIR = path.join(__dirname, "../fixtures", `hand-r1-features-v${HAND_GESTURE_FEATURES_VERSION}`);
const UPDATE = process.env.ML_FIXTURES_UPDATE === "1";

const r6 = (v: number) => (Object.is(v, -0) ? 0 : Math.round(v * 1e6) / 1e6);
type FrameJson = { sampleId: string; hands: { joints: [number, number][] }[] };
const frameJson = (f: CanonicalHand2DFrame): FrameJson => ({
  sampleId: f.sampleId,
  hands: f.hands.map((h) => ({ joints: h.joints.map((p) => [r6(p.x), r6(p.y)] as [number, number]) })),
});
const frameFrom = (j: FrameJson): CanonicalHand2DFrame =>
  canonicalHand2DFrame(j.sampleId, j.hands.map((h) => canonicalHand2D(h.joints.map(([x, y]) => ({ x, y })))));
const make = (id: string, ...hands: Vec2[][]) => canonicalHand2DFrame(id, hands.map(canonicalHand2D));

function run(input: FrameJson) {
  const frame = frameFrom(input);
  const r = buildHandGestureStaticFeatures(frame);
  return {
    handValidity: frame.hands.map((h) => ({ valid: h.valid, invalidReason: h.invalidReason })),
    slotHandIndices: r.slotHandIndices,
    palmScale: r.slots.map((s) => (s ? s.palmScale : null)),
    features: Array.from(r.features),
  };
}

const left = imageHand({ wrist: { x: 0.32, y: 0.55 }, size: 0.06, angleDeg: 35, flipX: true });
const right = imageHand({ wrist: { x: 0.61, y: 0.52 }, size: 0.055, angleDeg: -30 });
const CASES: { name: string; description: string; frame: CanonicalHand2DFrame }[] = [
  { name: "single-upright", description: "one open hand, palm axis exactly image-up", frame: make("single-upright", imageHand({ wrist: { x: 0.5, y: 0.7 } })) },
  { name: "single-rotated", description: "raised-thumb pose rotated 150° clockwise", frame: make("single-rotated", imageHand({ wrist: { x: 0.4, y: 0.3 }, size: 0.07, angleDeg: 150, pose: "thumbRaised" })) },
  { name: "single-outside-image", description: "hand partly outside [0,1]; coordinates are not clamped", frame: make("single-outside-image", imageHand({ wrist: { x: 0.98, y: 1.04 }, size: 0.08, angleDeg: 200 })) },
  { name: "two-hands-reversed-input", description: "two hands given right-first; slots follow wrist x", frame: make("two-hands-reversed-input", right, left) },
  { name: "two-hands-mirrored", description: "the previous frame after mirrorCanonicalHand2DFrame", frame: mirrorCanonicalHand2DFrame(make("two-hands-mirrored", right, left)) },
  { name: "two-hands-one-invalid", description: "second hand has a degenerate palm: valid hand in slot A, pair zero", frame: make("two-hands-one-invalid", left.map(() => ({ x: 0.2, y: 0.2 })), right) },
  { name: "empty", description: "no hands: all zeros", frame: make("empty") },
];

const contract = {
  description: "Hand-gesture 2D static contract. Spec: docs/perception/hand-gesture-2d-foundation.md.",
  versions: HAND_GESTURE_2D_CONTRACT_VERSIONS,
  constants: { HAND_2D },
  joints: CANONICAL_HAND_JOINTS,
  coordinates: "image-normalized: x / width (right), y / height (down), unmirrored source image, not clamped",
  features: { dtype: "float32", size: HAND_GESTURE_FEATURE_LAYOUT.size, layout: HAND_GESTURE_FEATURE_LAYOUT, names: HAND_GESTURE_FEATURE_NAMES },
};

function check(file: string, value: unknown) {
  const content = JSON.stringify(value, null, 1) + "\n";
  const full = path.join(DIR, file);
  if (UPDATE || !existsSync(full)) {
    mkdirSync(DIR, { recursive: true });
    writeFileSync(full, content);
  }
  expect(readFileSync(full, "utf8")).toBe(content);
}

describe("hand-gesture 2D golden fixtures", () => {
  it("contract.json", () => check("contract.json", contract));
  for (const c of CASES) {
    it(`${c.name}.json`, () => {
      const input = JSON.parse(JSON.stringify(frameJson(c.frame))) as FrameJson;
      check(`${c.name}.json`, { fixture: c.name, description: c.description, versions: HAND_GESTURE_2D_CONTRACT_VERSIONS, input, expected: run(input) });
    });
  }
  it("augmentation-parity.json (reference for training-time feature-space transforms in Python)", () => {
    // Base F, plus F RECOMPUTED by the production path after the canonical mirror / anisotropic transforms.
    // research/hand-gestures/training/hand_mlp_augment.py must reproduce `mirrored` and `scaled` from `base` alone.
    const SCALES: [number, number][] = [[1, 1.15], [1.15, 1], [0.87, 1], [1, 0.87], [1.1, 0.9]];
    const frames = [
      ...CASES.filter((c) => ["single-upright", "single-rotated", "single-outside-image", "two-hands-reversed-input"].includes(c.name)).map((c) => ({ name: c.name, frame: c.frame })),
      { name: "two-hands-rotated", frame: make("two-hands-rotated", imageHand({ wrist: { x: 0.3, y: 0.4 }, size: 0.05, angleDeg: 110 }), imageHand({ wrist: { x: 0.7, y: 0.65 }, size: 0.08, angleDeg: -60, pose: "thumbRaised" })) },
    ];
    const f = (fr: CanonicalHand2DFrame) => Array.from(buildHandGestureStaticFeatures(fr).features);
    check("augmentation-parity.json", {
      fixture: "augmentation-parity",
      description: "F before/after mirrorCanonicalHand2DFrame and scaleCanonicalHand2DFrame({sx, sy}), all recomputed by R1",
      versions: HAND_GESTURE_2D_CONTRACT_VERSIONS,
      scales: SCALES,
      cases: frames.map(({ name, frame }) => ({
        name,
        base: f(frame),
        mirrored: f(mirrorCanonicalHand2DFrame(frame)),
        scaled: SCALES.map(([sx, sy]) => f(scaleCanonicalHand2DFrame(frame, { sx, sy }))),
      })),
    });
  });

  it("every case exercises what it claims", () => {
    const out = Object.fromEntries(CASES.map((c) => [c.name, run(frameJson(c.frame))]));
    expect(out["two-hands-reversed-input"].slotHandIndices).toEqual([1, 0]);
    expect(out["two-hands-mirrored"].slotHandIndices).toEqual([0, 1]);
    expect(out["two-hands-one-invalid"]).toMatchObject({ slotHandIndices: [1, null], handValidity: [{ valid: false }, { valid: true }] });
    expect(out["single-outside-image"].handValidity).toEqual([{ valid: true, invalidReason: null }]);
    expect(out.empty.features.every((v) => v === 0)).toBe(true);
  });
});
