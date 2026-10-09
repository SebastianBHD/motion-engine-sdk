/**
 * TS ⇄ Python parity fixtures (tests/fixtures/preprocessing-v<PREPROCESSING_VERSION>/*.json).
 *
 * Each fixture holds a small canonical INPUT and the EXPECTED output of the shared
 * preprocessing, computed by this implementation FROM THE SERIALIZED INPUT (so the
 * JSON alone is sufficient for a Python port). This test fails if the output of the
 * current code differs from the committed files by a single bit.
 *
 * Regenerate (only together with a PREPROCESSING/SCHEMA version bump, or for new cases):
 *   ML_FIXTURES_UPDATE=1 npx vitest run tests/perception/preprocessingParity.test.ts
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Vec3 } from "@/math/types";
import { CANONICAL_BODY_JOINTS, CANONICAL_BODY_PARENTS } from "@/perception/canonical/canonicalBodySpec";
import { CANONICAL_HAND_JOINTS, CANONICAL_HAND_PARENTS, CANONICAL_HANDEDNESS } from "@/perception/canonical/canonicalHandSpec";
import type { CanonicalBodyFrame, CanonicalHandFrame, CanonicalPoint, CanonicalSide } from "@/perception/canonical/types";
import * as CONSTANTS from "@/perception/constants";
import { normalizeHandFrame } from "@/perception/preprocessing/handNormalization";
import { BODY_WINDOW_LAYOUT, HAND_FRAME_LAYOUT, HAND_WINDOW_LAYOUT } from "@/perception/tensors";
import { lastGridIndexAtOrBefore } from "@/perception/temporal/grid";
import { prepareSequence, splitBySequence } from "@/perception/temporal/sequence";
import type { WindowSpec } from "@/perception/temporal/windowing";
import { ML_CONTRACT_VERSIONS, PREPROCESSING_VERSION } from "@/perception/versions";
import { type BodyWindow, buildBodyWindow, buildHandWindow } from "@/perception/windows";
import {
  bodyFrame,
  bodyFrames,
  compose,
  FRAME_MS,
  handFrame,
  mirrorPoint,
  nest,
  pitch,
  placeHand,
  rightHandLocal,
  roll,
  scaleBy,
  translateBy,
  yaw,
} from "./builders";

const DIR = path.join(__dirname, "../fixtures", `preprocessing-v${PREPROCESSING_VERSION}`);
const UPDATE = process.env.ML_FIXTURES_UPDATE === "1";

// ---------------------------------------------------------------------------
// Serialization (plain JSON; positions as [x, y, z]; inputs rounded to 6 decimals for readability)

const r6 = (v: number) => (Object.is(v, -0) ? 0 : Math.round(v * 1e6) / 1e6);
const v3 = (p: Vec3) => [r6(p.x), r6(p.y), r6(p.z)];
const pointJson = (p: CanonicalPoint) => ({ position: v3(p.position), confidence: r6(p.confidence), valid: p.valid });
const bodyJson = (f: CanonicalBodyFrame) => ({
  timestampMs: r6(f.timestampMs),
  sequenceId: f.sequenceId,
  joints: f.joints.map(pointJson),
  translation: pointJson(f.translation),
});
const handJson = (f: CanonicalHandFrame) => ({
  timestampMs: r6(f.timestampMs),
  sequenceId: f.sequenceId,
  side: f.side,
  valid: f.valid,
  joints: f.joints ? f.joints.map(v3) : null,
  placedInBodyFrame: f.placedInBodyFrame,
  trackId: f.trackId,
});

type Json = ReturnType<typeof bodyJson>;
type HJson = ReturnType<typeof handJson>;
const vec = (a: number[]): Vec3 => ({ x: a[0], y: a[1], z: a[2] });
const pointFrom = (p: Json["translation"]): CanonicalPoint => ({ position: vec(p.position), confidence: p.confidence, valid: p.valid });
const bodyFrom = (j: Json): CanonicalBodyFrame => ({
  timestampMs: j.timestampMs,
  sequenceId: j.sequenceId,
  joints: j.joints.map(pointFrom),
  translation: pointFrom(j.translation),
  rejectedReason: null,
});
const handFrom = (j: HJson): CanonicalHandFrame => ({ ...j, side: j.side as CanonicalSide, joints: j.joints ? j.joints.map(vec) : null });

/** Pretty JSON with numeric arrays kept on one line (small, diff-friendly files). */
function stringify(value: unknown, indent = ""): string {
  if (Array.isArray(value)) {
    if (value.every((v) => typeof v !== "object" || v === null)) return JSON.stringify(value);
    const inner = indent + "  ";
    return `[\n${value.map((v) => inner + stringify(v, inner)).join(",\n")}\n${indent}]`;
  }
  if (value && typeof value === "object") {
    const inner = indent + "  ";
    const entries = Object.entries(value).filter(([, v]) => v !== undefined);
    return `{\n${entries.map(([k, v]) => `${inner}${JSON.stringify(k)}: ${stringify(v, inner)}`).join(",\n")}\n${indent}}`;
  }
  return JSON.stringify(value);
}

// ---------------------------------------------------------------------------
// Expected-output builders (from the serialized input only)

const bodyExpected = (w: BodyWindow | null) => {
  if (!w) return null;
  const T = w.gridIndices.length;
  const n = w.normalization;
  return {
    gridIndices: w.gridIndices,
    timestampsMs: w.timestampsMs,
    normalization: {
      usable: n.usable,
      reason: n.reason,
      scale: n.scale,
      scaleSampleCount: n.scaleSampleCount,
      yawEstimated: n.yawEstimated,
      yawCos: n.yawCos,
      yawSin: n.yawSin,
      yawRad: n.yawRad,
    },
    fill: w.fill,
    tensors: {
      positions: nest(w.tensors.positions, [T, 15, 3]),
      mask: nest(w.tensors.mask, [T, 15]),
      root: nest(w.tensors.root, [T, 3]),
      rootMask: Array.from(w.tensors.rootMask),
    },
  };
};

type BodyInput = { anchorMs: number; endIndex: number; spec: WindowSpec; frames: Json[] };
const runBody = (i: BodyInput) => bodyExpected(buildBodyWindow(i.frames.map(bodyFrom), i.anchorMs, i.endIndex, i.spec));

type SeqInput = { spec: WindowSpec; frames: Json[] };
/** Offline procedure: split by sequence → prepare → anchor = first sample → latest full window. */
function runSequences(i: SeqInput) {
  const out: Record<string, unknown> = {};
  for (const [id, frames] of splitBySequence(i.frames.map(bodyFrom))) {
    const p = prepareSequence(frames);
    const anchorMs = p[0].timestampMs;
    const endIndex = lastGridIndexAtOrBefore(anchorMs, p[p.length - 1].timestampMs);
    out[id] = { anchorMs, endIndex, window: bodyExpected(buildBodyWindow(p, anchorMs, endIndex, i.spec)) };
  }
  return out;
}

type HandFrameInput = { frame: HJson };
function runHandFrame(i: HandFrameInput) {
  const o = normalizeHandFrame(handFrom(i.frame));
  return { local: nest(o.local, [21, 3]), orientation: Array.from(o.orientation), handMask: Array.from(o.handMask), palmScale: o.palmScale };
}

type HandWindowInput = { anchorMs: number; endIndex: number; spec: WindowSpec; side: CanonicalSide; handFrames: HJson[]; bodyFrames: Json[] | null };
function runHandWindow(i: HandWindowInput) {
  const body = i.bodyFrames ? buildBodyWindow(i.bodyFrames.map(bodyFrom), i.anchorMs, i.endIndex, i.spec) : null;
  const w = buildHandWindow(i.handFrames.map(handFrom), i.side, i.anchorMs, i.endIndex, i.spec, body)!;
  const T = w.gridIndices.length;
  return {
    gridIndices: w.gridIndices,
    timestampsMs: w.timestampsMs,
    bodyNormalization: body ? bodyExpected(body)!.normalization : null,
    palmScale: w.palmScale,
    tensors: {
      local: nest(w.tensors.local, [T, 21, 3]),
      orientation: nest(w.tensors.orientation, [T, 6]),
      handMask: Array.from(w.tensors.handMask),
      wrist: nest(w.tensors.wrist, [T, 3]),
      wristMask: Array.from(w.tensors.wristMask),
    },
  };
}

// ---------------------------------------------------------------------------
// Cases

const S4 = { length: 4, stride: 1 };
const body4 = (o: Parameters<typeof bodyFrames>[2] = {}): BodyInput => ({ anchorMs: 0, endIndex: 3, spec: S4, frames: bodyFrames(4, 0, o).map(bodyJson) });
const toCam = (t: (p: Vec3) => Vec3) => ({ transform: t, translation: t({ x: 0, y: 0.9, z: -2.5 }) });
const wristMove = (t: number) => ({ pose: { leftWrist: { x: 0.24 + 0.0005 * t, y: -0.03, z: 0.02 } } });
const HAND_WRIST: Vec3 = { x: -0.24, y: -0.03, z: 0.02 };
const R_HAND = placeHand(rightHandLocal(0.35, 0.1), HAND_WRIST, compose(yaw(0.3), pitch(-0.2)));

type Case = { name: string; description: string; kind: string; input: unknown; run: (input: never) => unknown };
const CASES: Case[] = [
  { name: "body-neutral", kind: "bodyWindow", description: "Standing, full body, 4 frames exactly on the 30 Hz grid.", input: body4(), run: runBody },
  { name: "body-translated", kind: "bodyWindow", description: "body-neutral moved in the camera frame: identical positions; root unchanged (static).", input: body4(toCam(translateBy({ x: 1.3, y: -0.4, z: 2.2 }))), run: runBody },
  { name: "body-scaled", kind: "bodyWindow", description: "body-neutral 1.25× larger: identical positions, scale 0.45.", input: body4({ transform: scaleBy(1.25) }), run: runBody },
  { name: "body-yaw-rotated", kind: "bodyWindow", description: "body-neutral turned 35° about +Y: identical positions, yawRad −35°.", input: body4({ transform: yaw((35 * Math.PI) / 180) }), run: runBody },
  { name: "body-pitched", kind: "bodyWindow", description: "Bowing 25°: pitch is NOT normalized (differs from body-neutral).", input: body4({ transform: pitch((25 * Math.PI) / 180) }), run: runBody },
  { name: "body-upper-only", kind: "bodyWindow", description: "Hips/legs invalid, no translation: legs+pelvis masked, rootMask 0.", input: body4({ invalid: ["pelvis", "leftHip", "leftKnee", "leftAnkle", "rightHip", "rightKnee", "rightAnkle"], translation: null }), run: runBody },
  { name: "body-missing-arm", kind: "bodyWindow", description: "Left elbow + wrist invalid throughout.", input: body4({ invalid: ["leftElbow", "leftWrist"] }), run: runBody },
  {
    name: "body-irregular-timestamps",
    kind: "bodyWindow",
    description: "Runtime-like irregular timestamps (anchor 1000.5 ms); left wrist moves linearly in time.",
    input: { anchorMs: 1000.5, endIndex: 7, spec: { length: 6, stride: 1 }, frames: [0, 47, 91, 139, 178, 231, 270].map((d) => bodyJson(bodyFrame(1000.5 + d, wristMove(d)))) },
    run: runBody,
  },
  {
    name: "body-short-gap",
    kind: "bodyWindow",
    description: "Left wrist invalid for 2 samples; valid neighbours 120 ms apart → interpolated.",
    input: { anchorMs: 0, endIndex: 5, spec: { length: 6, stride: 1 }, frames: [0, 40, 80, 120, 160].map((t) => bodyJson(bodyFrame(t, { ...wristMove(t), invalid: t === 40 || t === 80 ? ["leftWrist"] : [] }))) },
    run: runBody,
  },
  {
    name: "body-long-gap",
    kind: "bodyWindow",
    description: "No samples between 40 and 240 ms (> 150 ms): everything masked inside the gap.",
    input: { anchorMs: 0, endIndex: 7, spec: { length: 8, stride: 1 }, frames: [0, 40, 240].map((t) => bodyJson(bodyFrame(t, wristMove(t)))) },
    run: runBody,
  },
  {
    name: "body-session-boundary",
    kind: "bodySequences",
    description: "Two sessions interleaved in one list: processed independently (split → prepare → anchor = first sample → latest window). Nothing is interpolated across sessions.",
    input: {
      spec: { length: 3, stride: 1 },
      frames: [
        ...[0, 33, 66, 100].map((t) => bodyJson(bodyFrame(t, { sequenceId: "A", ...wristMove(t) }))),
        ...[80, 113, 146, 180].map((t) => bodyJson(bodyFrame(t, { sequenceId: "B", transform: translateBy({ x: 0.5, y: 0, z: 0 }) }))),
      ],
    },
    run: runSequences,
  },
  {
    name: "body-root-motion",
    kind: "bodyWindow",
    description: "Stepping sideways 5 cm per frame toward the subject's left: local pose static, root x increases.",
    input: body4((i) => ({ translation: { x: 0.05 * i, y: 0.9, z: -2.5 } })),
    run: runBody,
  },
  {
    name: "body-jump",
    kind: "bodyWindow",
    description: "Jump-like vertical root trajectory with slight knee bend; 6 frames, stride 1.",
    input: {
      anchorMs: 0,
      endIndex: 5,
      spec: { length: 6, stride: 1 },
      frames: bodyFrames(6, 0, (i) => ({
        translation: { x: 0, y: 0.9 + [0, -0.05, 0.12, 0.25, 0.12, 0][i], z: -2.5 },
        pose: i === 1 ? { leftKnee: { x: 0.1, y: -0.4, z: 0.08 }, rightKnee: { x: -0.1, y: -0.4, z: 0.08 } } : {},
      })).map(bodyJson),
    },
    run: runBody,
  },
  {
    name: "body-stride-2",
    kind: "bodyWindow",
    description: "Model stride 2 (15 Hz effective) over 8 grid steps; wrist moving.",
    input: { anchorMs: 0, endIndex: 7, spec: { length: 4, stride: 2 }, frames: Array.from({ length: 8 }, (_, i) => bodyJson(bodyFrame(i * FRAME_MS, wristMove(i * FRAME_MS)))) },
    run: runBody,
  },
  { name: "hand-right-frame", kind: "handFrame", description: "Right hand, fingers slightly curled, rotated in the camera frame.", input: { frame: handJson(handFrame(0, { joints: R_HAND })) }, run: runHandFrame },
  {
    name: "hand-left-mirrored-frame",
    kind: "handFrame",
    description: "Anatomical LEFT hand = exact mirror of hand-right-frame: expected output identical to it.",
    input: { frame: handJson(handFrame(0, { side: "left", joints: R_HAND.map(mirrorPoint) })) },
    run: runHandFrame,
  },
  {
    name: "hand-rotated-palm-frame",
    kind: "handFrame",
    description: "hand-right-frame's shape turned (roll 90°, yaw 90°): same local shape, different orientation.",
    input: { frame: handJson(handFrame(0, { joints: placeHand(rightHandLocal(0.35, 0.1), HAND_WRIST, compose(roll(Math.PI / 2), yaw(Math.PI / 2))) })) },
    run: runHandFrame,
  },
  {
    name: "hand-degenerate-frame",
    kind: "handFrame",
    description: "Index/middle/pinky MCP collapsed onto one point: palm frame undefined → handMask 0, zeros.",
    input: { frame: handJson(handFrame(0, { joints: R_HAND.map((p, i) => ([5, 9, 17].includes(i) ? { ...R_HAND[9] } : p)) })) },
    run: runHandFrame,
  },
  {
    name: "hand-window-no-body",
    kind: "handWindow",
    description: "Right hand over 4 grid steps without any body relation: shape/orientation present, wristMask 0.",
    input: { anchorMs: 0, endIndex: 3, spec: S4, side: "right", handFrames: [0, 1, 2, 3].map((i) => handJson(handFrame(i * FRAME_MS, { joints: R_HAND }))), bodyFrames: null },
    run: runHandWindow,
  },
  {
    name: "hand-window-with-body",
    kind: "handWindow",
    description: "Left hand at the body's left wrist, turned body (yaw 20°). Step 2 missing (bridged), step 4 not placed in the body frame, step 5 another track.",
    input: {
      anchorMs: 0,
      endIndex: 5,
      spec: { length: 6, stride: 1 },
      side: "left",
      bodyFrames: bodyFrames(6, 0, { transform: yaw(0.35) }).map(bodyJson),
      handFrames: [0, 1, 2, 3, 4, 5].map((i) => {
        const wrist = yaw(0.35)({ x: 0.24, y: -0.03, z: 0.02 });
        const joints = placeHand(rightHandLocal(0.2 * i, 0), { x: 0, y: 0, z: 0 }).map((p) => translateBy(wrist)(mirrorPoint(p)));
        return handJson(handFrame(i * FRAME_MS, { side: "left", joints: i === 2 ? null : joints, placed: i !== 4, trackId: i === 5 ? 9 : 1 }));
      }),
    },
    run: runHandWindow,
  },
];

// ---------------------------------------------------------------------------

const contract = {
  description: "ML input contract (Phase 1.5). Formulas: docs/perception/phase-1.5.md.",
  versions: ML_CONTRACT_VERSIONS,
  constants: CONSTANTS,
  body: { joints: CANONICAL_BODY_JOINTS, parents: CANONICAL_BODY_PARENTS },
  hand: { joints: CANONICAL_HAND_JOINTS, parents: CANONICAL_HAND_PARENTS, canonicalHandedness: CANONICAL_HANDEDNESS },
  tensors: { dtype: "float32", order: "row-major", bodyWindow: BODY_WINDOW_LAYOUT, handFrame: HAND_FRAME_LAYOUT, handWindow: HAND_WINDOW_LAYOUT },
};

function check(file: string, content: string) {
  const full = path.join(DIR, file);
  if (UPDATE || !existsSync(full)) {
    mkdirSync(DIR, { recursive: true });
    writeFileSync(full, content + "\n");
  }
  expect(readFileSync(full, "utf8")).toBe(content + "\n");
}

describe("parity fixtures", () => {
  it("contract.json", () => check("contract.json", stringify(contract)));

  const outputs = new Map<string, unknown>();
  for (const c of CASES) {
    it(`${c.name}.json`, () => {
      // Expected output is computed from the SERIALIZED input, exactly as Python will read it.
      const input = JSON.parse(JSON.stringify(c.input));
      const expected = c.run(input as never);
      outputs.set(c.name, expected);
      check(`${c.name}.json`, stringify({ fixture: c.name, kind: c.kind, description: c.description, versions: ML_CONTRACT_VERSIONS, input, expected }));
    });
  }

  it("fixtures encode the invariants they claim", () => {
    const pos = (name: string) => (outputs.get(name) as { tensors: { positions: number[][][] } }).tensors.positions;
    // Inputs are stored rounded to 6 decimals: ±5e-7 m ÷ scale (0.36 m body, ~0.09 m palm) bounds the
    // difference between two DIFFERENT fixtures that should be equivalent.
    const close = (a: unknown, b: unknown, eps = 1e-5) =>
      (a as number[][][]).flat(2).forEach((v, i) => expect(Math.abs(v - (b as number[][][]).flat(2)[i])).toBeLessThan(eps));
    for (const n of ["body-translated", "body-scaled", "body-yaw-rotated"]) close(pos(n), pos("body-neutral"));
    expect(outputs.get("hand-left-mirrored-frame")).toEqual(outputs.get("hand-right-frame"));
    const rot = outputs.get("hand-rotated-palm-frame") as { local: number[][]; orientation: number[] };
    const base = outputs.get("hand-right-frame") as { local: number[][]; orientation: number[] };
    close([rot.local], [base.local], 5e-5);
    expect(rot.orientation).not.toEqual(base.orientation);
    expect((outputs.get("hand-degenerate-frame") as { handMask: number[] }).handMask).toEqual([0]);
  });
});
