/**
 * TrackingMode + Body Readiness Gate: Body Actions V1 only ever sees clean full-body windows in Full Body mode;
 * Hands are never gated; the gate is deterministic (observation time) and does not alter tensors.
 */
import { describe, expect, it } from "vitest";
import { CANONICAL_BODY_JOINTS, type CanonicalBodyJoint } from "@/perception/canonical/canonicalBodySpec";
import type { CanonicalBodyFrame } from "@/perception/canonical/types";
import { BodyActionRuntime } from "@/perception/bodyActions/runtime/BodyActionRuntime";
import type { BodyActionBackend } from "@/perception/bodyActions/runtime/OnnxBodyActionBackend";
import {
  BodyReadinessGate, fullBodyWindowCoverage, READINESS_ENTER_MS, READINESS_EXIT_MS, readinessGuidance,
} from "@/perception/bodyActions/runtime/bodyReadiness";
import { BODY_ACTION_V1_CAPABILITY, HAND_GESTURE_V1_CAPABILITY, modelEnabledIn, POSE_TRACKING_REQUIRED } from "@/runtime/capabilities";
import { TRACKING_MODES } from "@/motion/trackingMode";
import { TrackingModeStore } from "@/runtime/TrackingModeStore";
import { bodyStream, type BodyStreamOptions } from "../fixtures/bodyStream";
import { BODY_METADATA, simulate } from "./bodySimulation";

// ---------------------------------------------------------------------------------------------- helpers
const frame = (t: number, invalid: CanonicalBodyJoint[] = [], root = true): CanonicalBodyFrame => ({
  timestampMs: t, sequenceId: "s", rejectedReason: null,
  joints: CANONICAL_BODY_JOINTS.map(j => ({ position: { x: 0, y: 0, z: 0 }, confidence: 1, valid: !invalid.includes(j) })),
  translation: { position: { x: 0, y: 0, z: 0 }, confidence: 1, valid: root },
});
const run = (gate: BodyReadinessGate, from: number, to: number, invalid: CanonicalBodyJoint[] = [], root = true) => {
  const seen = new Set<string>();
  for (let t = from; t <= to; t += 1000 / 30) { gate.update(frame(t, invalid, root)); seen.add(gate.current); }
  return seen;
};
const ANKLES: CanonicalBodyJoint[] = ["leftAnkle", "rightAnkle"];
const KNEES: CanonicalBodyJoint[] = ["leftKnee", "rightKnee"];
const HIPS: CanonicalBodyJoint[] = ["leftHip", "rightHip", "pelvis"];
const FULL: BodyStreamOptions = { flickeringLegs: false, dropoutRate: 0 };
const UPPER_ONLY: BodyStreamOptions = { legConfidence: 0, hipConfidence: 0, dropoutRate: 0 };
/** A continuous session whose visibility changes at `atMs` (same session id, continuing timestamps). */
const phases = (...parts: { opts: BodyStreamOptions; ms: number }[]) => {
  let start = 1000;
  return parts.flatMap((p, i) => { const s = bodyStream({ seed: 40 + i, ...p.opts, startMs: start, durationMs: p.ms, sessionId: "phases", hands: true }); start += p.ms; return s; });
};
const confidentBackend = (): BodyActionBackend => ({
  initialize: async () => {}, dispose() {},
  run: async () => ({ logits: Float32Array.from({ length: 17 }, (_, i) => (i === 9 ? 9 : 0)), dims: [1, 17], latencyMs: 1 }),
});

// ---------------------------------------------------------------------------------------------- gate unit
describe("Body Readiness Gate (Full Body, hysteresis on observation time)", () => {
  it("1. a complete body becomes READY after the enter period, ACQUIRING before", () => {
    const g = new BodyReadinessGate();
    expect(run(g, 0, READINESS_ENTER_MS - 40)).toEqual(new Set(["acquiring"]));
    run(g, READINESS_ENTER_MS, READINESS_ENTER_MS + 40);
    expect(g.current).toBe("ready");
    expect(g.snapshot()).toMatchObject({ missingJoints: [], missingRegions: [], rootValid: true, frameComplete: true });
  });
  it.each([["2. ankles", ANKLES], ["3. knees", KNEES], ["4. hips", HIPS]] as const)("%s missing never becomes READY", (_, missing) => {
    const g = new BodyReadinessGate();
    expect(run(g, 0, 5000, [...missing])).toEqual(new Set(["not_ready"]));
    expect(g.snapshot().missingJoints).toEqual(expect.arrayContaining([...missing]));
  });
  it("4b. invalid root alone never becomes READY", () => {
    const g = new BodyReadinessGate();
    expect(run(g, 0, 5000, [], false)).toEqual(new Set(["not_ready"]));
    expect(g.snapshot()).toMatchObject({ rootValid: false, missingRegions: ["root"] });
  });
  it("5. single-frame flicker does not leave READY", () => {
    const g = new BodyReadinessGate();
    run(g, 0, 600);
    for (let k = 0; k < 10; k++) {
      g.update(frame(700 + k * 100, ["leftAnkle"]));
      expect(g.current).toBe("temporarily_partial");
      g.update(frame(733 + k * 100));
      expect(g.current).toBe("ready");
    }
  });
  it("6. a persistently missing required joint leaves READY after the exit period", () => {
    const g = new BodyReadinessGate();
    run(g, 0, 600);
    const seen = run(g, 633, 633 + READINESS_EXIT_MS - 40, ["rightAnkle"]);
    expect(seen).toEqual(new Set(["temporarily_partial"]));
    run(g, 633 + READINESS_EXIT_MS, 633 + READINESS_EXIT_MS + 40, ["rightAnkle"]);
    expect(g.current).toBe("not_ready");
  });
  it("entering requires UNINTERRUPTED completeness; a restart (mode change) re-acquires from scratch", () => {
    const g = new BodyReadinessGate();
    run(g, 0, 300); g.update(frame(333, ANKLES)); run(g, 366, 700);
    expect(g.current).toBe("acquiring");
    run(g, 733, 800); expect(g.current).toBe("ready");
    expect(g.restartAcquisition()).toMatchObject({ from: "ready", to: "acquiring" });
    run(g, 833, 833 + READINESS_ENTER_MS - 40); expect(g.current).toBe("acquiring");
    run(g, 833 + READINESS_ENTER_MS, 833 + READINESS_ENTER_MS + 40); expect(g.current).toBe("ready");
  });
  it("guidance is derived from which anatomy is missing; the joint list stays available", () => {
    const g = new BodyReadinessGate();
    const say = (invalid: CanonicalBodyJoint[], root = true) => { g.reset(); run(g, 0, 500, invalid, root); return readinessGuidance(g.snapshot()); };
    expect(say(ANKLES)).toMatch(/feet are visible/);
    expect(say([...KNEES, ...ANKLES])).toMatch(/lower body is outside/);
    expect(say([...HIPS, ...KNEES, ...ANKLES], false)).toMatch(/lower body is outside/);
    expect(say(["leftHip", "pelvis"], false)).toMatch(/hips/);
    expect(say(["leftWrist", "leftElbow"])).toMatch(/Center yourself/);
    expect(say(CANONICAL_BODY_JOINTS.slice())).toMatch(/no body/);
    expect(say([])).toBeNull();
  });
  it("clean-window rule: every joint and root mask over all 30 timesteps", () => {
    const mask = new Float32Array(30 * 15).fill(1), rootMask = new Float32Array(30).fill(1);
    expect(fullBodyWindowCoverage({ mask, rootMask }).clean).toBe(true);
    mask[0 * 15 + 11] = 0; // left ankle missing at the OLDEST timestep only
    expect(fullBodyWindowCoverage({ mask, rootMask })).toMatchObject({ clean: false, incompleteJoints: [{ joint: "leftAnkle", validSteps: 29 }] });
    mask[11] = 1; rootMask[3] = 0;
    expect(fullBodyWindowCoverage({ mask, rootMask })).toMatchObject({ clean: false, rootSteps: 29 });
  });
});

describe("capabilities are separate from the tracking mode", () => {
  it("Body Actions V1 runs only in Full Body; Hand Gestures in every mode; Pose stays on (hand-side evidence)", () => {
    for (const mode of TRACKING_MODES) {
      expect(modelEnabledIn(BODY_ACTION_V1_CAPABILITY, mode)).toBe(mode === "fullBody");
      expect(modelEnabledIn(HAND_GESTURE_V1_CAPABILITY, mode)).toBe(true);
      expect(POSE_TRACKING_REQUIRED[mode]).toBe(true);
    }
    expect(BODY_ACTION_V1_CAPABILITY.requiresFullBody).toBe(true);
  });
});

// ---------------------------------------------------------------------------------------------- runtime: Full Body
describe("Full Body runtime gating", () => {
  it("7. Body ONNX is never called while NOT READY (upper body only for 5 s); Hands keep predicting (11)", async () => {
    const r = await simulate(bodyStream({ seed: 3, durationMs: 5000, hands: true, ...UPPER_ONLY }), { withHands: true });
    expect(r.bodyCalls).toHaveLength(0);
    const s = r.runtime.getSnapshot();
    expect(s.readiness.status).toBe("not_ready");
    expect(s.counters.blockedNotReady).toBeGreaterThan(30);
    expect(r.records.every(w => w.status === "blocked_not_ready" && w.gate.readiness === "not_ready")).toBe(true);
    expect(r.hands!.getSnapshot().completed).toBeGreaterThan(30);
  });

  it("8/24/25. after stepping back, inference waits for a CLEAN window made entirely of full-body history", async () => {
    const stream = phases({ opts: UPPER_ONLY, ms: 2500 }, { opts: FULL, ms: 4000 });
    const switchAt = 1000 + 2500;
    const r = await simulate(stream);
    const anchor = stream[0].observation.timestamp;
    const first = r.records.find(w => w.status === "inferred")!;
    expect(first).toBeDefined();
    // The submitted window starts (minus the 150 ms interpolation reach) after the person became fully visible.
    expect(anchor + first.startMs).toBeGreaterThanOrEqual(switchAt);
    expect(first.gate).toMatchObject({ allowed: true, windowClean: true, readiness: "ready" });
    // While history still contained partial-body steps, READY windows were blocked as incomplete — never submitted.
    const contaminated = r.records.filter(w => w.gate.readiness === "ready" && anchor + w.startMs < switchAt);
    expect(contaminated.length).toBeGreaterThan(5);
    expect(contaminated.every(w => w.status === "blocked_incomplete_window" && !w.gate.allowed)).toBe(true);
    expect(r.bodyCalls[0]).toBeGreaterThan(switchAt + 1900);
  });

  it("9/10/22. persistent readiness loss: inference stops, accepted released, raw kept as LAST RAW (not expired)", async () => {
    const stream = phases({ opts: FULL, ms: 4000 }, { opts: UPPER_ONLY, ms: 3000 });
    const r = await simulate(stream, { backend: confidentBackend(), withHands: true });
    const lossAt = 1000 + 4000;
    expect(r.bodyCalls.length).toBeGreaterThan(10);
    expect(r.bodyCalls.every(t => t < lossAt + READINESS_EXIT_MS + 100)).toBe(true);
    const s = r.runtime.getSnapshot();
    expect(s.readiness.status).toBe("not_ready");
    expect(s.counters.readinessLosses).toBe(1);
    expect(s.decision.detected).toBeNull();
    expect(s.raw?.ranked[0].label).toBe("jump up");               // diagnostic LAST RAW…
    expect(s.rawStale).toMatchObject({ reason: "body_not_ready" }); // …explicitly non-actionable, and not expired
    expect(s.counters.rawClearsByReason.raw_expired).toBe(0);
    expect(r.hands!.getSnapshot().completed).toBeGreaterThan(50);   // hands never stopped
  });

  it("brief flicker while READY does not stop inference or release the accepted action", async () => {
    const r = await simulate(bodyStream({ seed: 5, durationMs: 5000, flickeringLegs: false, dropoutRate: 0.08 }), { backend: confidentBackend() });
    const s = r.runtime.getSnapshot();
    expect(s.counters.readinessLosses).toBe(0);
    expect(s.decision.detected?.label).toBe("jump up");
    expect(r.bodyCalls.length).toBeGreaterThan(30);
  });

  it("26. readiness decisions are polling-independent: same submitted set at 33 / 83 / 250 ms", async () => {
    const stream = phases({ opts: UPPER_ONLY, ms: 1500 }, { opts: FULL, ms: 3000 }, { opts: UPPER_ONLY, ms: 1000 }, { opts: FULL, ms: 3000 });
    const runs = await Promise.all([33, 83, 250].map(pollMs => simulate(stream, { pollMs, hz: 3.75 })));
    const allowed = runs.map(r => r.records.filter(w => w.gate.allowed).map(w => `${w.id.key}:${w.tensorHash}`));
    expect(allowed[0].length).toBeGreaterThan(5);
    expect(allowed[1]).toEqual(allowed[0]);
    expect(allowed[2]).toEqual(allowed[0]);
    const gated = runs.map(r => new Map(r.records.map(w => [w.id.key, [w.status, w.gate.readiness, w.tensorHash]])));
    for (const [k, v] of gated[2]) expect(gated[0].get(k)).toEqual(v);
  });
});

// ---------------------------------------------------------------------------------------------- modes
describe("Upper Body / Hands Only modes", () => {
  const stream = bodyStream({ seed: 9, durationMs: 4000, hands: true, ...FULL });
  it.each(["upperBody", "handsOnly"] as const)("13/16. %s: Body V1 never runs even with a perfect full body; 14/17. Hands identical to Full Body", async mode => {
    const [full, other] = await Promise.all([simulate(stream, { withHands: true }), simulate(stream, { withHands: true, trackingMode: mode })]);
    expect(other.bodyCalls).toHaveLength(0);
    expect(full.bodyCalls.length).toBeGreaterThan(10);
    const s = other.runtime.getSnapshot();
    expect(other.runtime.trackingMode.current).toBe(mode);
    expect(s).toMatchObject({ readiness: { status: "disabled" }, raw: null });
    expect(other.records.every(w => w.status === "blocked_tracking_mode" && w.gate.trackingMode === mode)).toBe(true);
    // 12. Body mode/readiness never change Hand features or Hand logits.
    expect(other.handInputs.length).toBeGreaterThan(30);
    expect(other.handInputs).toEqual(full.handInputs);
    expect(other.hands!.getSnapshot().completed).toBe(full.hands!.getSnapshot().completed);
    // 15. Pose keeps flowing (buffer / tracking unaffected): windows are still built, only not submitted.
    expect(s.fillCount).toBe(30);
    expect(other.records.map(w => w.tensorHash)).toEqual(full.records.map(w => w.tensorHash));
  });

  it("12. Full Body NOT READY vs Upper Body: Hand inputs identical on the same partial-body stream", async () => {
    const partial = bodyStream({ seed: 10, durationMs: 3500, hands: true, ...UPPER_ONLY });
    const [a, b] = await Promise.all([simulate(partial, { withHands: true }), simulate(partial, { withHands: true, trackingMode: "upperBody" })]);
    expect(a.handInputs.length).toBeGreaterThan(20);
    expect(a.handInputs).toEqual(b.handInputs);
  });
});

describe("mode transitions", () => {
  const stream = bodyStream({ seed: 12, durationMs: 7000, hands: true, ...FULL });
  it("19/21/23. Full → Upper / Hands stops Body immediately, releases accepted, leaves Hands untouched", async () => {
    for (const mode of ["upperBody", "handsOnly"] as const) {
      const base = await simulate(stream, { withHands: true, backend: confidentBackend() });
      const r = await simulate(stream, { withHands: true, backend: confidentBackend(), modeChanges: [{ at: 4000, mode }] });
      expect(r.bodyCalls.length).toBeGreaterThan(5);
      expect(r.bodyCalls.every(t => t < 4000)).toBe(true);
      const s = r.runtime.getSnapshot();
      expect(s.decision.detected).toBeNull();
      expect(s.rawStale).toMatchObject({ reason: "tracking_mode" });
      expect(r.handInputs).toEqual(base.handInputs);
    }
  });

  it("20/22. Upper / Hands → Full enters ACQUIRING and only infers after readiness + clean history", async () => {
    for (const from of ["upperBody", "handsOnly"] as const) {
      let now = 0;
      const calls: number[] = [];
      const modeStore = new TrackingModeStore();
      const rt = new BodyActionRuntime(() => ({ ...confidentBackend(), run: async () => { calls.push(now); return confidentBackend().run(new Float32Array()); } }), async () => BODY_METADATA, () => now, modeStore);
      await rt.initialize();
      modeStore.set(from);
      const flush = async () => { for (let i = 0; i < 10; i++) await Promise.resolve(); };
      for (const f of stream) {
        now = f.observation.timestamp;
        if (now >= 4000 && modeStore.current !== "fullBody") {
          modeStore.set("fullBody");
          expect(rt.getSnapshot().readiness.status).toBe("acquiring");
          expect(rt.getSnapshot().decision.detected).toBeNull();
        }
        rt.push(f.observation, f.raw); rt.tick(); await flush();
      }
      expect(calls.length).toBeGreaterThan(5);
      expect(calls[0]).toBeGreaterThanOrEqual(4000 + READINESS_ENTER_MS);
    }
  });
});

describe("recorder carries tracking mode and readiness", () => {
  it("28/29. exports mode, readiness policy/transitions and per-window gate; recording stays passive", async () => {
    const stream = phases({ opts: UPPER_ONLY, ms: 2000 }, { opts: FULL, ms: 3000 });
    const changes = [{ at: 5800, mode: "upperBody" as const }];
    const [plain, rec] = await Promise.all([simulate(stream, { modeChanges: changes }), simulate(stream, { modeChanges: changes, record: "idle_standing" })]);
    const r = JSON.parse(JSON.stringify(rec.recording));
    expect(r).toMatchObject({ version: 3, trackingMode: "fullBody", readinessPolicy: { enterMs: 400, exitMs: 300, requiresRoot: true }, trackingModeChanges: [{ mode: "upperBody", atMs: 5800 }] });
    expect(JSON.stringify(r)).not.toMatch(/captureMode|capture_mode/);
    expect(r.readinessPolicy.requiredJoints).toEqual([...CANONICAL_BODY_JOINTS]);
    expect(r.readinessTransitions.map((x: { transition: { to: string } }) => x.transition.to)).toEqual(expect.arrayContaining(["acquiring", "ready", "disabled"]));
    const statuses = new Set(r.windows.map((w: { status: string }) => w.status));
    for (const s of ["blocked_not_ready", "blocked_incomplete_window", "inferred", "blocked_tracking_mode"]) expect(statuses).toContain(s);
    for (const w of r.windows) expect(Object.keys(w.gate).sort()).toEqual(["allowed", "blockedReason", "incompleteJoints", "missingJoints", "missingRegions", "readiness", "rootSteps", "rootValid", "trackingMode", "windowClean"]);
    const strip = (xs: typeof plain.records) => xs.map(w => [w.id.key, w.status, w.tensorHash, w.logits, w.gate.allowed]);
    expect(strip(rec.records)).toEqual(strip(plain.records));
    expect(rec.bodyCalls).toEqual(plain.bodyCalls);
  });
});
