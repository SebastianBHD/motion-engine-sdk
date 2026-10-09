/**
 * Frozen Body Actions V1 manifests (research/body-actions/manifests): structural invariants. The policy itself is tested in research/body-actions/training/.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { CANONICAL_RATE_HZ } from "@/perception/constants";
import { PREPROCESSING_VERSION, BODY_SCHEMA_VERSION } from "@/perception/versions";
import { windowDurationMs, windowSpanMs } from "@/perception/temporal/windowing";

const DIR = path.join(__dirname, "manifests");
const json = (f: string) => JSON.parse(readFileSync(path.join(DIR, f), "utf8"));
const list = (s: string) => readFileSync(path.join(DIR, `${s}.txt`), "utf8").split("\n").filter(Boolean);
const SPLITS = ["train", "validation", "test"] as const;
const STEM = /^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})$/;

const config = json("dataset-config.json");
const actions = json("actions.json");
const lists = Object.fromEntries(SPLITS.map((s) => [s, list(s)])) as Record<(typeof SPLITS)[number], string[]>;

describe("Body Actions V1 (frozen) manifests", () => {
  it("is frozen at version 1.0.0 on the current contracts", () => {
    expect(config).toMatchObject({ name: "body-actions", version: "1.0.0", status: "frozen" });
    expect(config.contracts).toMatchObject({ bodySchemaVersion: BODY_SCHEMA_VERSION, preprocessingVersion: PREPROCESSING_VERSION });
    expect(JSON.stringify(config)).not.toMatch(/\/Users\/|\/home\/|[A-Z]:\\/); // no machine paths
  });

  it("17 classes, contiguous 0..16, deterministic order by NTU id; 3 postponed", () => {
    const classes = actions.classes as { index: number; ntuAction: number; ntuCode: string }[];
    expect(classes.map((c) => c.index)).toEqual([...Array(17).keys()]);
    expect(classes.map((c) => c.ntuAction)).toEqual([6, 7, 8, 9, 10, 22, 23, 24, 26, 27, 31, 35, 38, 39, 40, 42, 43]);
    classes.forEach((c) => expect(c.ntuCode).toBe(`A${String(c.ntuAction).padStart(3, "0")}`));
    expect(actions.postponed.map((p: { ntuAction: number }) => p.ntuAction)).toEqual([5, 34, 36]);
    expect(config.actions.ntuActionIds).toEqual(classes.map((c) => c.ntuAction));
  });

  it("temporal target: T=30 at stride 2 over 30 Hz = 15 Hz, 2 s", () => {
    const t = config.temporal;
    expect(t).toMatchObject({ sourceFps: 30, modelFps: 15, sourceStride: 2, T: 30, historySeconds: 2, spanSourceFrames: 59 });
    expect(t.sourceFps).toBe(CANONICAL_RATE_HZ);
    expect(windowDurationMs({ length: t.T, stride: t.sourceStride })).toBe(2000);
    expect(windowSpanMs({ length: t.T, stride: t.sourceStride }) * (t.sourceFps / 1000) + 1).toBeCloseTo(59, 9);
    expect(t.completeSequenceResampling).toBe(false);
  });

  it("subjects: disjoint, cover 1..40, test = official NTU test group", () => {
    const s = config.subjects;
    const [tr, va, te] = [new Set<number>(s.train), new Set<number>(s.validation), new Set<number>(s.test)];
    const inter = (a: Set<number>, b: Set<number>) => [...a].filter((x) => b.has(x));
    expect(inter(tr, va)).toEqual([]);
    expect(inter(tr, te)).toEqual([]);
    expect(inter(va, te)).toEqual([]);
    expect([...tr, ...va, ...te].sort((a, b) => a - b)).toEqual([...Array(40).keys()].map((i) => i + 1));
    expect([...te].sort((a, b) => a - b)).toEqual([...Array(40).keys()].map((i) => i + 1).filter((p) => !s.officialTrainSubjects.includes(p)));
    expect([...tr, ...va].sort((a, b) => a - b)).toEqual(s.officialTrainSubjects);
  });

  it("manifests: valid stems, sorted, no duplicates, no cross-split recording, subjects/actions match", () => {
    const seen = new Set<string>();
    const ids = new Set<number>(config.actions.ntuActionIds);
    for (const split of SPLITS) {
      const names = lists[split];
      expect(names).toEqual([...names].sort());
      expect(new Set(names).size).toBe(names.length);
      for (const n of names) {
        const m = STEM.exec(n);
        expect(m).not.toBeNull();
        expect(config.subjects[split]).toContain(Number(m![3]));
        expect(ids.has(Number(m![5]))).toBe(true);
        expect(seen.has(n)).toBe(false);
        seen.add(n);
      }
    }
  });

  it("every excluded recording has a known reason; included + excluded = 17 × 948 recordings exactly once", () => {
    const ex = json("excluded.json");
    const reasons = new Set(Object.keys(ex.reasons));
    for (const e of ex.excluded) expect(reasons.has(e.reason)).toBe(true);
    const all = [...SPLITS.flatMap((s) => lists[s]), ...ex.excluded.map((e: { recording: string }) => e.recording)];
    expect(all).toHaveLength(17 * 948);
    expect(new Set(all).size).toBe(17 * 948);
  });

  it("statistics agree with the manifests; train classes near-balanced (max/min < 1.10)", () => {
    const st = json("statistics.json");
    for (const s of SPLITS) expect(st.recordings[s]).toBe(lists[s].length);
    for (let i = 0; i < 17; i++) {
      const code = actions.classes[i].ntuCode;
      for (const s of SPLITS) expect(st.perClass[String(i)][s].recordings).toBe(lists[s].filter((n) => n.endsWith(code)).length);
    }
    expect(st.trainClassBalance.maxOverMin).toBeLessThan(1.1);
  });

  it("the shipped Body Actions V1 model uses exactly the frozen manifest class table", () => {
    const metadata = JSON.parse(readFileSync(path.join(__dirname, "../..", "public/models/body-actions-v1/body_action_lstm_v1.metadata.json"), "utf8"));
    expect(metadata.classes).toEqual(actions.classes);
  });
});
