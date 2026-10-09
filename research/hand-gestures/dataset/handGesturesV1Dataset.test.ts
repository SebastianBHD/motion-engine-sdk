/**
 * Hand Gestures V1 HaGRID export: class contract, split / leakage / missing-user policy, sample extraction,
 * no_gesture provenance + sampling, deterministic ordering and bytes, traceability, streaming reader.
 * Synthetic annotation trees only (the full corpus is never read by unit tests).
 */
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import type { Vec2 } from "@/math/types";
import { adaptHagridSample } from "../hagrid";
import { HAND_GESTURES_V1_CLASSES, HAND_GESTURES_V1_LABELS } from "@/perception/handGestures/model/contract";
import { buildHandGestureStaticFeatures } from "@/perception/handGestures/model/hand2DFeatures";
import { buildHandGesturesV1, type BuildResult } from "./hagridV1Builder";
import { HAGRID_V1_SOURCE, sourceRole } from "./hagridV1Policy";
import { writeHandGesturesV1Artifact } from "./hagridV1Writer";
import { iterateJsonObjectEntries, type JsonStreamStats } from "./jsonObjectStream";
import { DEFAULT_NO_GESTURE_SAMPLING, type NoGestureCandidate, selectNoGesture, userFirstDraw } from "./noGestureSampler";
import { imageHand } from "../../../tests/handGestures/hand2DBuilders";

// ------------------------------------------------------------------------------------------- synthetic HaGRID

const box = (pts: Vec2[], pad = 0.01) => {
  const xs = pts.map((p) => p.x);
  const ys = pts.map((p) => p.y);
  return [Math.min(...xs) - pad, Math.min(...ys) - pad, Math.max(...xs) - Math.min(...xs) + 2 * pad, Math.max(...ys) - Math.min(...ys) + 2 * pad];
};
const lm = (pts: Vec2[]) => pts.map((p) => [p.x, p.y]);
const uid = (n: string) => n.padEnd(32, "0");
type Hand = { pts: Vec2[]; label: string; landmarks?: unknown };
const rec = (user: string, hands: Hand[], swap = false) => ({
  bboxes: hands.map((h) => box(h.pts)),
  labels: hands.map((h) => h.label),
  hand_landmarks: (swap ? [...hands].reverse() : hands).map((h) => h.landmarks ?? lm(h.pts)),
  united_bbox: null,
  united_label: null,
  user_id: user,
  meta: { age: [30], gender: ["female"], race: [null] },
});
const G = (label: string, x = 0.3, angle = 0) => ({ pts: imageHand({ wrist: { x, y: 0.6 }, size: 0.05, angleDeg: angle, pose: "thumbRaised" }), label });
const N = (x = 0.75) => ({ pts: imageHand({ wrist: { x, y: 0.8 }, size: 0.045, angleDeg: 170 }), label: "no_gesture" });
const pairL = (label: string) => ({ pts: imageHand({ wrist: { x: 0.35, y: 0.6 }, size: 0.05, angleDeg: 40, flipX: true }), label });
const pairR = (label: string) => ({ pts: imageHand({ wrist: { x: 0.55, y: 0.6 }, size: 0.05, angleDeg: -40 }), label });

const LEAK = uid("leak");
function syntheticTree(): Record<string, Record<string, unknown>> {
  return {
    "train/like.json": {
      "a-aligned": rec(uid("u1"), [G("like"), N()]),
      "b-single": rec(uid("u2"), [G("like", 0.4, 30)]),
      "c-swapped": rec(uid("u3"), [G("like", 0.25), N(0.8)], true),
      "d-missing-user": rec("", [G("like"), N()]),
      "e-leak": rec(LEAK, [G("like")]),
      "f-empty-landmarks": rec(uid("u4"), [{ ...G("like"), landmarks: [] }]),
      "g-two-like-boxes": rec(uid("u5"), [G("like", 0.2), G("like", 0.7)]),
    },
    "train/no_gesture.json": {
      "n1": rec(uid("u6"), [N(0.5)]),
      "n2": rec(uid("u7"), [N(0.3), N(0.75)]),
    },
    "train/hand_heart.json": {
      "h1": rec(uid("u8"), [pairR("hand_heart"), pairL("hand_heart")]),
      "h2-one-hand": rec(uid("u9"), [pairL("hand_heart"), { ...pairR("hand_heart"), landmarks: [] }]),
    },
    "train/holy.json": { "x1": rec(uid("u10"), [pairL("holy"), pairR("holy")]) },
    "train/hand_heart2.json": { "x2": rec(uid("u11"), [pairL("hand_heart2"), pairR("hand_heart2")]) },
    "train/stop.json": { "x3": rec(uid("u12"), [G("stop"), N()]) },
    "val/like.json": { "v1": rec(uid("v1"), [G("like"), N()]) },
    "val/no_gesture.json": { "v2": rec(uid("v2"), [N(0.4)]) },
    "test/like.json": { "t1": rec(LEAK, [G("like")]) },
    "test/stop.json": { "t2": rec(uid("t2"), [G("stop")]) },
  };
}

function writeTree(tree: Record<string, Record<string, unknown>>): string {
  const root = mkdtempSync(path.join(os.tmpdir(), "hagrid-synth-"));
  for (const s of ["train", "val", "test"]) mkdirSync(path.join(root, s, ".ipynb_checkpoints"), { recursive: true });
  for (const [rel, data] of Object.entries(tree)) writeFileSync(path.join(root, rel), JSON.stringify(data, null, 4));
  writeFileSync(path.join(root, "train/.ipynb_checkpoints/like-checkpoint.json"), "{}");
  return root;
}

const build = (root: string) => buildHandGesturesV1(root, { sampling: DEFAULT_NO_GESTURE_SAMPLING });
const ROOT = writeTree(syntheticTree());
const RESULT = build(ROOT);
const pc = (cls: string, split: string) => (RESULT.report.perClass as Record<string, Record<string, Record<string, unknown>>>)[cls][split] as Record<string, number> & { rejectedByReason: Record<string, number> };
const rowsOf = (r: BuildResult, split: "train" | "val" | "test") => r.splits[split].rows;

// ------------------------------------------------------------------------------------------------- tests

describe("A. frozen 17-class contract", () => {
  it("exact ids and names", () => {
    expect(HAND_GESTURES_V1_LABELS).toEqual([
      "no_gesture", "like", "dislike", "fist", "palm", "peace", "ok", "point", "middle_finger",
      "rock", "call", "one", "four", "grip", "hand_heart", "take_picture", "timeout",
    ]);
    HAND_GESTURES_V1_CLASSES.forEach((c, i) => expect(c.id).toBe(i));
    expect(HAND_GESTURES_V1_CLASSES.filter((c) => c.kind === "twoHand").map((c) => c.name)).toEqual(["hand_heart", "take_picture", "timeout"]);
  });

  it("each class has exactly one HaGRID source; hand_heart2 / holy / everything else are excluded", () => {
    expect(HAGRID_V1_SOURCE.hand_heart).toBe("hand_heart");
    expect(Object.values(HAGRID_V1_SOURCE)).not.toContain("hand_heart2");
    for (const s of ["holy", "hand_heart2", "stop", "three", "xsign", "thumb_index"]) expect(sourceRole(s)).toBe("excluded");
    expect(sourceRole("no_gesture")).toBe("dedicatedNoGesture");
    expect(sourceRole("timeout")).toBe("twoHandGesture");
    expect(sourceRole("grip")).toBe("singleHandGesture");
  });
});

describe("B–E. policy", () => {
  it("B. out-of-contract sources never produce rows (not even no_gesture) and are counted as excluded", () => {
    const all = [...rowsOf(RESULT, "train"), ...rowsOf(RESULT, "val"), ...rowsOf(RESULT, "test")];
    expect(all.some((r) => ["holy", "hand_heart2", "stop"].includes(r.sourceClass))).toBe(false);
    for (const r of all.filter((x) => x.classId === 0)) {
      expect(["dedicated_no_gesture", "secondary_no_gesture"]).toContain(r.provenance);
      expect(["no_gesture", "like"]).toContain(r.sourceClass); // secondary only from V1 single-hand files
    }
    expect(RESULT.report.excludedRecordsBySource).toEqual({ train: { hand_heart2: 1, holy: 1, stop: 1 }, val: {}, test: { stop: 1 } });
  });

  it("C. records with a missing user id are removed (with their secondary no_gesture candidate)", () => {
    expect(pc("like", "train").removedMissingUser).toBe(1);
    expect(pc("no_gesture", "train").removedMissingUser).toBe(1);
    expect(RESULT.report.missingUserRecordsBySource).toEqual({ train: { like: 1 }, val: {}, test: {} });
    expect(rowsOf(RESULT, "train").some((r) => r.imageId === "d-missing-user")).toBe(false);
  });

  it("D. a user seen in test is removed from train; test keeps the record", () => {
    expect(pc("like", "train").removedLeakage).toBe(1);
    expect(RESULT.report.leakage).toEqual({ removedTrainRecordsBySource: { like: 1 }, users: [LEAK] });
    expect(rowsOf(RESULT, "test").map((r) => r.imageId)).toEqual(["t1"]);
  });

  it("E. user intersections after filtering are empty; a val ∩ test overlap fails loudly", () => {
    expect((RESULT.report.users as { intersectionsAfterFiltering: unknown }).intersectionsAfterFiltering).toEqual({ "train&val": 0, "train&test": 0, "val&test": 0 });
    const train = new Set(rowsOf(RESULT, "train").map((r) => r.userId));
    for (const s of ["val", "test"] as const) for (const r of rowsOf(RESULT, s)) expect(train.has(r.userId)).toBe(false);
    const bad = syntheticTree();
    bad["test/stop.json"] = { t2: rec(uid("v1"), [G("stop")]) }; // v1 is a val user
    expect(() => build(writeTree(bad))).toThrow(/val ∩ test/);
  });
});

describe("F–H. sample extraction", () => {
  const direct = (sourceFile: string, imageId: string, boxIndices: number[]) => {
    const record = syntheticTree()[sourceFile][imageId];
    const r = adaptHagridSample({ imageId, record, boxIndices });
    if (!r.ok) throw new Error(r.reason);
    return buildHandGestureStaticFeatures(r.frame).features;
  };
  const rowFeatures = (split: "train" | "val" | "test", i: number) => RESULT.splits[split].X.subarray(i * 92, (i + 1) * 92);

  it("F. single-hand rows use only the gesture box (slot A), even with swapped landmark order", () => {
    const like = rowsOf(RESULT, "train").filter((r) => r.className === "like");
    expect(like.map((r) => r.imageId)).toEqual(["a-aligned", "b-single", "c-swapped"]);
    const swapped = like.find((r) => r.imageId === "c-swapped")!;
    expect(swapped).toMatchObject({ boxIndices: [0], landmarkSetIndices: [1], handCount: 1 });
    expect(Array.from(rowFeatures("train", swapped.row))).toEqual(Array.from(direct("train/like.json", "c-swapped", [0])));
    for (const r of like) expect([rowFeatures("train", r.row)[42], rowFeatures("train", r.row)[85], rowFeatures("train", r.row)[91]]).toEqual([1, 0, 0]);
    expect(pc("like", "train").rejectedByReason).toEqual({ multipleGestureBoxes: 1, noLandmarks: 1 });
  });

  it("G. secondary no_gesture rows use the no_gesture box (geometric), dedicated rows one hand per box", () => {
    const ng = rowsOf(RESULT, "train").filter((r) => r.classId === 0);
    expect(ng.map((r) => [r.provenance, r.imageId, r.boxIndices[0], r.landmarkSetIndices[0]])).toEqual([
      ["secondary_no_gesture", "a-aligned", 1, 1],
      ["secondary_no_gesture", "c-swapped", 1, 0], // swapped: the no_gesture box owns landmark set 0
      ["dedicated_no_gesture", "n1", 0, 0],
      ["dedicated_no_gesture", "n2", 0, 0],
      ["dedicated_no_gesture", "n2", 1, 1],
    ]); // sourceFile order: train/like.json (secondary) < train/no_gesture.json (dedicated)
    const swappedNg = ng.find((r) => r.imageId === "c-swapped")!;
    expect(Array.from(rowFeatures("train", swappedNg.row))).toEqual(Array.from(direct("train/like.json", "c-swapped", [1])));
  });

  it("H. two-hand rows need two distinct valid hands; one usable hand is rejected, never downgraded", () => {
    const heart = rowsOf(RESULT, "train").filter((r) => r.className === "hand_heart");
    expect(heart.map((r) => [r.imageId, r.handCount, r.boxIndices])).toEqual([["h1", 2, [0, 1]]]);
    expect(rowFeatures("train", heart[0].row)[91]).toBe(1);
    expect(pc("hand_heart", "train")).toMatchObject({ candidates: 2, eligible: 1, rejected: 1, twoHandIncomplete: 1, rejectedByReason: { noLandmarks: 1 } });
  });
});

describe("I–J. no_gesture sampling", () => {
  const cand = (user: string, i: number, src = "like", prov: NoGestureCandidate["provenance"] = "secondary_no_gesture"): NoGestureCandidate => ({
    row: 0, sampleId: `${src}/${user}/${i}`, userId: user, sourceClass: src, provenance: prov,
  });
  const pool = [...Array.from({ length: 100 }, (_, i) => cand("prolific", i)), cand("b", 0), cand("c", 0), cand("d", 0, "fist")].map((c, i) => ({ ...c, row: i }));

  it("I. deterministic for a fixed seed; different seeds may differ", () => {
    const a = userFirstDraw(pool, 10, 1, true).map((c) => c.row);
    expect(userFirstDraw(pool, 10, 1, true).map((c) => c.row)).toEqual(a);
    expect(new Set(userFirstDraw(pool, 50, 1, true).map((c) => c.row)).size).toBe(50);
  });

  it("J. user-first: every user contributes before any user contributes twice", () => {
    const picked = userFirstDraw(pool, 4, 7, true);
    expect(new Set(picked.map((c) => c.userId))).toEqual(new Set(["prolific", "b", "c", "d"]));
    const six = userFirstDraw(pool, 6, 7, true);
    expect(six.filter((c) => c.userId === "prolific")).toHaveLength(3);
  });

  it("stratification interleaves a user's source classes", () => {
    const mixed = [...Array.from({ length: 6 }, (_, i) => cand("u", i, "like")), ...Array.from({ length: 6 }, (_, i) => cand("u", i, "fist"))].map((c, i) => ({ ...c, row: i }));
    const two = userFirstDraw([...mixed, cand("v", 0)].map((c, i) => ({ ...c, row: i })), 3, 3, true).filter((c) => c.userId === "u");
    expect(new Set(two.map((c) => c.sourceClass))).toEqual(new Set(["like", "fist"]));
  });

  it("budget = multiple × median gesture-class count; all dedicated kept, secondary fills the rest", () => {
    const cands = [cand("d1", 0, "no_gesture", "dedicated_no_gesture"), cand("d2", 0, "no_gesture", "dedicated_no_gesture"), ...Array.from({ length: 20 }, (_, i) => cand(`s${i}`, 0))].map((c, i) => ({ ...c, row: i }));
    const sel = selectNoGesture({ ...DEFAULT_NO_GESTURE_SAMPLING, budget: { kind: "gestureMedianMultiple", multiple: 2 } }, "train", cands, [3, 5, 4]);
    expect(sel).toMatchObject({ budget: 8, dedicatedSelected: 2, secondaryBudget: 6, secondarySelected: 6 });
    expect(sel.rows).toEqual([...sel.rows].sort((a, b) => a - b));
    expect(sel.rows.slice(0, 2)).toEqual([0, 1]);
  });
});

describe("K–Q. export determinism, traceability, format, streaming", () => {
  it("K. rows are ordered by (classId, sourceFile, imageId, provenance, boxIndices)", () => {
    for (const s of ["train", "val", "test"] as const) {
      const rows = rowsOf(RESULT, s);
      rows.forEach((r, i) => expect(r.row).toBe(i));
      const key = (r: (typeof rows)[number]) => [String(r.classId).padStart(2, "0"), r.sourceFile, r.imageId, r.provenance === "gesture" ? 0 : r.provenance === "dedicated_no_gesture" ? 1 : 2, r.boxIndices.join(",")].join("|");
      expect(rows.map(key)).toEqual([...rows.map(key)].sort());
    }
  });

  it("L / O. every exported row equals the production adapter + R1 output of its traced HaGRID record", () => {
    const tree = syntheticTree();
    for (const s of ["train", "val", "test"] as const) {
      for (const r of rowsOf(RESULT, s)) {
        const res = adaptHagridSample({ imageId: r.imageId, record: tree[r.sourceFile][r.imageId], boxIndices: r.boxIndices });
        expect(res.ok).toBe(true);
        if (!res.ok) continue;
        expect(res.landmarkSetIndices).toEqual(r.landmarkSetIndices);
        const f = buildHandGestureStaticFeatures(res.frame).features;
        expect(Buffer.from(RESULT.splits[s].X.buffer, r.row * 368, 368)).toEqual(Buffer.from(f.buffer));
      }
    }
    const src = readFileSync(path.join(__dirname, "hagridV1Builder.ts"), "utf8") + readFileSync(path.join(__dirname, "hagridV1Policy.ts"), "utf8");
    expect(src).toContain("buildHandGestureStaticFeatures(e.frame)");
    expect(src).toContain("adaptHagridSample(");
    expect(src).not.toMatch(/Math\.(atan2|cos|sin|hypot)|palmScale\s*=|orientation\s*=/); // no feature math duplicated
  });

  it("M / N. X is float32 [N × 92]; no NaN / ∞ / all-zero rows; masks match handCount", () => {
    for (const s of ["train", "val", "test"] as const) {
      const d = RESULT.splits[s];
      expect(d.X).toBeInstanceOf(Float32Array);
      expect(d.X.length).toBe(d.rows.length * 92);
      const v = (RESULT.report.featureValidity as Record<string, { eligible: Record<string, number> }>)[s].eligible;
      expect([v.nan, v.inf, v.allZero, v.maskViolations]).toEqual([0, 0, 0, 0]);
    }
  });

  it("P. two exports of the same input are byte-identical; the artifact round-trips its manifest", () => {
    const outA = mkdtempSync(path.join(os.tmpdir(), "hg-a-"));
    const outB = mkdtempSync(path.join(os.tmpdir(), "hg-b-"));
    writeHandGesturesV1Artifact(RESULT, outA, DEFAULT_NO_GESTURE_SAMPLING, { sourceRoot: "synthetic" });
    writeHandGesturesV1Artifact(build(ROOT), outB, DEFAULT_NO_GESTURE_SAMPLING, { sourceRoot: "synthetic" });
    const list = (d: string): string[] => readdirSync(d, { recursive: true }).map(String).filter((f) => statSync(path.join(d, f)).isFile()).sort();
    expect(list(outA)).toEqual(list(outB));
    for (const f of list(outA)) expect(readFileSync(path.join(outB, f)).equals(readFileSync(path.join(outA, f))), f).toBe(true);
    const lines = gunzipSync(readFileSync(path.join(outA, "manifest/train.jsonl.gz"))).toString("utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(lines.map((l) => l.sampleId)).toEqual(rowsOf(RESULT, "train").map((r) => r.sampleId));
  });

  it("committed mini artifact (Python loader fixture) is reproduced byte-for-byte", () => {
    // Regenerate: ML_FIXTURES_UPDATE=1 npx vitest run research/hand-gestures/dataset/handGesturesV1Dataset.test.ts
    const golden = path.join(__dirname, "../fixtures/hand-gestures-v1-mini");
    const fresh = mkdtempSync(path.join(os.tmpdir(), "hg-mini-"));
    writeHandGesturesV1Artifact(RESULT, fresh, DEFAULT_NO_GESTURE_SAMPLING, { sourceRoot: "synthetic" });
    const list = (d: string): string[] => readdirSync(d, { recursive: true }).map(String).filter((f) => statSync(path.join(d, f)).isFile()).sort();
    if (process.env.ML_FIXTURES_UPDATE === "1" || !existsSync(golden)) {
      for (const f of list(fresh)) {
        mkdirSync(path.dirname(path.join(golden, f)), { recursive: true });
        copyFileSync(path.join(fresh, f), path.join(golden, f));
      }
    }
    expect(list(golden)).toEqual(list(fresh));
    for (const f of list(fresh)) expect(readFileSync(path.join(golden, f)).equals(readFileSync(path.join(fresh, f))), f).toBe(true);
  });

  it("Q. the streaming reader matches JSON.parse while holding only ~one chunk + one entry", () => {
    const file = path.join(ROOT, "train/like.json");
    const stats: JsonStreamStats = { entries: 0, maxBufferChars: 0 };
    const entries = [...iterateJsonObjectEntries(file, { chunkBytes: 512, stats })];
    expect(Object.fromEntries(entries)).toEqual(JSON.parse(readFileSync(file, "utf8")));
    const largestEntry = Math.max(...Object.values(syntheticTree()["train/like.json"]).map((v) => JSON.stringify(v, null, 4).length));
    expect(stats.maxBufferChars).toBeLessThan(2 * 512 + 2 * largestEntry);
    expect(stats.maxBufferChars).toBeLessThan(statSync(file).size);
    const tricky = path.join(ROOT, "tricky.json");
    writeFileSync(tricky, '  {"a" : {"s": "x\\"}{,]", "n": [1e-3, -2]} , "b":null,"c":[[]],"d":12}  ');
    expect(Object.fromEntries(iterateJsonObjectEntries(tricky, { chunkBytes: 3 }))).toEqual(JSON.parse(readFileSync(tricky, "utf8")));
    writeFileSync(tricky, '{"a": {"b": [1, 2');
    expect(() => [...iterateJsonObjectEntries(tricky, { chunkBytes: 4 })]).toThrow(/truncated/);
  });
});
