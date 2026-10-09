/**
 * Body runtime regression: polling/cadence never change model input, RAW persists between valid inference
 * opportunities, Body is unaffected by the Hand runtime and by the diagnostic recorder, recordings reproduce
 * their tensors, motion diagnostics are deterministic.
 */
import { describe, expect, it } from "vitest";
import { BODY_ACTION_SPEC } from "@/perception/bodyActions/model/contract";
import { encodeBodyActionInput } from "@/perception/bodyActions/model/features";
import { bodyMotionDiagnostics } from "@/perception/bodyActions/diagnostics/bodyMotion";
import { fnv1aFloat32 } from "@/perception/bodyActions/diagnostics/tensorHash";
import { buildBodyWindow } from "@/perception/windows";
import { canonicalBodyFromObservation } from "@/perception/adapters/runtimeBodyAdapter";
import { gridTimeMs } from "@/perception/temporal/grid";
import type { CanonicalBodyFrame } from "@/perception/canonical/types";
import { rawStaleAfterMs } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { BodyWindowRecord } from "@/perception/bodyActions/diagnostics/diagnosticEvents";
import { expandBodyFrame, parseBodyRecording } from "@/perception/bodyActions/diagnostics/recording";
import { hzForWindowStep, windowStepForHz } from "@/perception/bodyActions/runtime/windowSchedule";
import { bodyStream } from "../fixtures/bodyStream";
import { BODY_METADATA, fakeBodyBackend, simulate } from "./bodySimulation";

const STATS = BODY_METADATA.inputEncoding.standardization;
const flicker = bodyStream({ seed: 7, durationMs: 5000 });
const byKey = (rs: BodyWindowRecord[]) => new Map(rs.filter(r => r.tensorHash).map(r => [r.id.key, r.tensorHash]));

/** Independent reference: the frozen buildBodyWindow over the whole stream truncated at the causal cutoff. */
function reference(frames: CanonicalBodyFrame[], anchor: number, end: number) {
  const t = gridTimeMs(anchor, end);
  const cutoff = Math.min(...frames.filter(f => f.timestampMs >= t).map(f => f.timestampMs));
  const w = buildBodyWindow(frames.filter(f => f.timestampMs <= cutoff), anchor, end, BODY_ACTION_SPEC)!;
  return { window: w, hash: fnv1aFloat32(encodeBodyActionInput(w.tensors, STATS)) };
}

describe("scheduler polling frequency does not alter unique temporal tensors", () => {
  it("33 / 83 / 250 ms polling: every evaluated window equals the offline causal reference, bit for bit", async () => {
    const frames = flicker.map(f => canonicalBodyFromObservation(f.observation));
    const anchor = flicker[0].observation.timestamp;
    const runs = await Promise.all([33, 83, 250].map(pollMs => simulate(flicker, { pollMs })));
    const keys = new Set<string>();
    for (const run of runs) {
      expect(run.records.length).toBeGreaterThan(5);
      for (const r of run.records) {
        if (!r.tensorHash) continue;
        keys.add(r.id.key);
        expect(r.tensorHash).toBe(reference(frames, anchor, r.id.endGridIndex).hash);
      }
    }
    // Shared windows between schedules are identical (subsumed by the reference check, asserted explicitly).
    const [a, b, c] = runs.map(r => byKey(r.records));
    for (const [k, h] of b) if (a.has(k)) expect(a.get(k)).toBe(h);
    for (const [k, h] of c) if (a.has(k)) expect(a.get(k)).toBe(h);
    expect(keys.size).toBeGreaterThan(20);
  });

  it("33 ms polling with k = 1 evaluates EVERY unique 15 Hz window exactly once", async () => {
    const { records, runtime } = await simulate(flicker, { pollMs: 33 });
    const ends = records.map(r => r.id.endGridIndex);
    expect(new Set(ends).size).toBe(ends.length);
    expect(ends.every((e, i) => e % 2 === 0 && (i === 0 || e === ends[i - 1] + 2))).toBe(true);
    const c = runtime.getSnapshot().counters;
    expect(c.supersededWindows).toBe(0);
    expect(c.uniqueWindowsAvailable).toBe(ends.length);
    expect(c.duplicateWindowsSkipped).toBeGreaterThan(0);
  });

  it("cadence (4 Hz → every 4th window) selects the SAME grid windows whatever the polling period", async () => {
    expect(windowStepForHz(4)).toBe(4);
    expect(hzForWindowStep(4)).toBe(3.75);
    const runs = await Promise.all([33, 83, 250].map(pollMs => simulate(flicker, { pollMs, hz: 4 })));
    const sets = runs.map(r => [...byKey(r.records)]);
    expect(sets[1]).toEqual(sets[0]);
    expect(sets[2]).toEqual(sets[0]);
    expect(sets[0].every(([k]) => Number(k.split(":")[1]) % 8 === 0)).toBe(true);
  });

  it("4 Hz vs 15 Hz: identical tensors for every shared window — lower cadence only evaluates a subset", async () => {
    const [fast, slow] = await Promise.all([simulate(flicker, { hz: 15 }), simulate(flicker, { hz: 4 })]);
    const f = byKey(fast.records), s = byKey(slow.records);
    expect(s.size).toBeLessThan(f.size);
    for (const [k, h] of s) expect(f.get(k)).toBe(h);
  });
});

describe("RAW persists between valid inference opportunities", () => {
  it("no-new-window, duplicate and cadence-skipped polls never clear raw (flicker stream with single-frame dropouts)", async () => {
    const dropouts = bodyStream({ seed: 5, durationMs: 5000, dropoutRate: 0.08, flickeringLegs: false }); // full body (gate READY)
    expect(dropouts.filter(f => !f.raw.body).length).toBeGreaterThan(5);
    for (const hz of [15, 4]) {
      const { rawStates, runtime } = await simulate(dropouts, { pollMs: 33, hz });
      const first = rawStates.findIndex(x => x !== null);
      expect(first).toBeGreaterThan(0);
      expect(rawStates.slice(first).every(x => x !== null)).toBe(true);
      const c = runtime.getSnapshot().counters;
      expect(c.rawPredictionClears).toBe(0);
      expect(c.duplicateWindowsSkipped).toBeGreaterThan(0);
      if (hz === 4) expect(c.rateLimited).toBeGreaterThan(0);
      if (hz === 15) expect(c.trackingInvalid).toBeGreaterThan(0); // dropouts did reject windows — raw survived them
    }
  });

  it("a busy worker does not clear raw; the explicit stale timeout does, with reason raw_expired", async () => {
    const backend = fakeBodyBackend();
    const base = backend.run;
    let hold = false;
    backend.run = x => hold ? new Promise(() => {}) : base(x);
    let now = 0;
    const { BodyActionRuntime } = await import("@/perception/bodyActions/runtime/BodyActionRuntime");
    const rt = new BodyActionRuntime(() => backend, async () => BODY_METADATA, () => now);
    await rt.initialize();
    const stream = bodyStream({ seed: 3, flickeringLegs: false, dropoutRate: 0, durationMs: 4000 });
    let i = 0;
    const advance = async (until: number) => {
      for (; i < stream.length && stream[i].observation.timestamp <= until; i++) { now = stream[i].observation.timestamp; rt.push(stream[i].observation, stream[i].raw); }
      now = until; rt.tick(); for (let k = 0; k < 10; k++) await Promise.resolve();
    };
    await advance(3100);
    const raw = rt.getSnapshot().raw;
    expect(raw).not.toBeNull();
    hold = true;
    await advance(3200); // submits a window that never completes
    for (let t = 3233; t < 3100 + rawStaleAfterMs(1); t += 33) { await advance(t); expect(rt.getSnapshot().raw).toBe(raw); }
    expect(rt.getSnapshot().counters.busySkipped).toBeGreaterThan(0);
    await advance(3100 + rawStaleAfterMs(1) + 40);
    expect(rt.getSnapshot()).toMatchObject({ raw: null, lastRawClear: { reason: "raw_expired" } });
  });
});

describe("determinism and isolation", () => {
  const strip = (rs: BodyWindowRecord[]) => rs.map(r => ({ key: r.id.key, status: r.status, hash: r.tensorHash, logits: r.logits, cutoff: r.cutoffMs, motion: r.motion }));

  it("an identical MotionObservation sequence produces identical tensors and results", async () => {
    const [a, b] = [await simulate(flicker), await simulate(bodyStream({ seed: 7, durationMs: 5000 }))];
    expect(strip(b.records)).toEqual(strip(a.records));
  });

  it("window identity is (sessionId, endGridIndex) with even ends; unique per evaluation", async () => {
    const { records } = await simulate(flicker, { pollMs: 83 });
    for (const r of records) {
      expect(r.id.key).toBe(`${r.id.sessionId}:${r.id.endGridIndex}`);
      expect(r.id.endGridIndex % 2).toBe(0);
      expect(r.endMs).toBeCloseTo(r.id.endGridIndex * 1000 / 30, 9);
    }
    expect(new Set(records.map(r => r.id.key)).size).toBe(records.length);
  });

  it("Body alone and Body + Hand runtime produce identical Body windows and results", async () => {
    const stream = bodyStream({ seed: 11, durationMs: 4500, hands: true });
    const alone = await simulate(stream);
    const both = await simulate(stream, { withHands: true });
    expect(both.hands!.getSnapshot().completed).toBeGreaterThan(10); // the Hand runtime really ran alongside
    expect(strip(both.records)).toEqual(strip(alone.records));
    expect(both.runtime.getSnapshot().counters).toEqual(alone.runtime.getSnapshot().counters);
  });

  it("the diagnostic recorder does not alter inference", async () => {
    const plain = await simulate(flicker);
    const recorded = await simulate(flicker, { record: "idle_standing" });
    expect(strip(recorded.records)).toEqual(strip(plain.records));
    expect(recorded.runtime.getSnapshot().counters).toEqual(plain.runtime.getSnapshot().counters);
    expect(recorded.recording!.windows).toHaveLength(plain.records.length);
  });
});

describe("diagnostic recording reproduces its windows", () => {
  it("JSON export → frames → frozen preprocessing + encoder reproduces every tensor hash and motion value", async () => {
    const { recording } = await simulate(flicker, { record: "idle_standing", hz: 5 });
    const rec = parseBodyRecording(JSON.parse(JSON.stringify(recording)));
    expect(rec).toMatchObject({ label: "idle_standing", labelGroup: "negative", expectedModelLabel: null, runtime: { windowStep: 3 } });
    expect(rec.windows.length).toBeGreaterThan(5);
    const sessions = new Map(rec.sessions.map(s => [s.sessionId, s]));
    for (const w of rec.windows.filter(x => x.tensorHash)) {
      const s = sessions.get(w.id.sessionId)!;
      const frames = s.frames.filter(f => f.t <= w.cutoffMs).map(f => expandBodyFrame(f, s.sessionId));
      const win = buildBodyWindow(frames, s.anchorMs, w.id.endGridIndex, BODY_ACTION_SPEC)!;
      expect(fnv1aFloat32(encodeBodyActionInput(win.tensors, STATS))).toBe(w.tensorHash);
      expect(bodyMotionDiagnostics(win.tensors, 2)).toEqual(w.motion);
    }
  });

  it("a recording started mid-session carries the pre-roll needed to rebuild its first windows", async () => {
    const half = flicker.filter(f => f.observation.timestamp < 4000);
    const { runtime } = await simulate(half);
    const { BodyDiagnosticRecorder } = await import("@/perception/bodyActions/diagnostics/BodyDiagnosticRecorder");
    const recorder = new BodyDiagnosticRecorder(runtime, () => 0);
    recorder.start("idle standing");
    const rec = recorder.stop()!;
    expect(rec.label).toBe("idle_standing");
    const frames = rec.sessions[0].frames;
    expect(frames.length).toBeGreaterThan(60); // ≥ 2 s of retained history
    expect(frames.at(-1)!.t - frames[0].t).toBeGreaterThan(2000 + 150);
  });
});

describe("motion diagnostics", () => {
  const T = 30, J = 15;
  const tensors = (f: (t: number, j: number) => [number, number, number] | null) => {
    const positions = new Float32Array(T * J * 3), mask = new Float32Array(T * J), root = new Float32Array(T * 3), rootMask = new Float32Array(T).fill(1);
    for (let t = 0; t < T; t++) {
      for (let j = 0; j < J; j++) { const p = f(t, j); if (p) { positions.set(p, (t * J + j) * 3); mask[t * J + j] = 1; } }
      root[t * 3] = t * 0.01;
    }
    return { positions, mask, root, rootMask };
  };
  it("still body → zero speed and spread; known linear motion → exact speed; masked steps and flips counted", () => {
    const still = bodyMotionDiagnostics(tensors(() => [0.1, 0.2, 0.3]), 2);
    expect(still).toMatchObject({ jointSpeed: 0, upperBodySpeed: 0, lowerBodySpeed: 0, poseStd: 0, jointCompleteness: 1, maskFlips: 0 });
    expect(still.rootSpeed).toBeCloseTo(0.01 * 15, 6);
    expect(still.rootDisplacement).toBeCloseTo(0.29, 6);
    // right wrist (8) moves 0.05 per timestep along x; left ankle (11) valid only on even timesteps
    const m = bodyMotionDiagnostics(tensors((t, j) => j === 8 ? [Math.fround(0.05 * t), 0, 0] : j === 11 && t % 2 ? null : [0, 0, 0]), 2);
    expect(m.upperBodySpeed).toBeCloseTo((0.05 * 15) / 7, 5); // 1 of 7 upper joints moves; pooled over pairs
    expect(m.lowerBodySpeed).toBe(0);
    expect(m.lowerBodyMaskFlips).toBe(29);
    expect(m.lowerBodyCompleteness).toBeCloseTo((7 * 30 - 15) / (7 * 30), 12);
  });
  it("is deterministic", () => {
    const t = tensors((t, j) => [Math.sin(t + j), Math.cos(t * j), t / 7]);
    expect(bodyMotionDiagnostics(t, 2)).toEqual(bodyMotionDiagnostics(t, 2));
  });
});
