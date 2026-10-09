import { describe, it, expect } from "vitest";
// The policy logic is exercised with the conservative preset (the values these tests were written for); the
// responsive DEFAULT_DECISION_SETTINGS are checked separately at the end of this file.
import { decide, emptyDecision, CONSERVATIVE_DECISION_SETTINGS as config, DEFAULT_DECISION_SETTINGS, validateDecisionSettings } from "@/perception/bodyActions/model/decision";
import { topK, type RawPrediction } from "@/perception/bodyActions/model/prediction";
const KICK = 7, SIT = 2, STAND = 3, CLAP = 4, STAGGER = 15, PICK = 0;
const labels = Array.from({ length: 17 }, (_, i) => ({ [KICK]: "kicking something", [SIT]: "sit down", [STAND]: "stand up", [CLAP]: "clapping", [STAGGER]: "staggering" }[i] ?? String(i)));
function raw(index = KICK, confidence = 0.9, timestampMs = 0): RawPrediction {
  const probabilities = Array.from({ length: 17 }, (_, i) => i === index ? confidence : (1 - confidence) / 16);
  return { timestampMs, logits: new Float32Array(17), probabilities, ranked: topK(probabilities, labels, 17) };
}
const accepted = (index = CLAP, now = 0) => decide(emptyDecision(), raw(index), now, { ...config, confirmationCount: 1 });

describe("action decisions", () => {
  it("exact observed kick: no action → 97.1, 94.4, 91.4 → detected on third evaluation", () => {
    let s = emptyDecision();
    const rows = [[155050, .971], [155550, .944], [155810, .914]];
    rows.forEach(([now, probability], i) => {
      s = decide(s, raw(KICK, probability, now), now, config);
      expect(s.diagnostics).toMatchObject({ candidateAction: { index: KICK }, candidateCount: i + 1,
        requiredCandidateCount: 3, enterThreshold: .85, enterThresholdPassed: true, cooldownActive: false });
      expect(s.detected?.index ?? null).toBe(i === 2 ? KICK : null);
    });
    expect(s.diagnostics?.decisionReason).toBe("candidate_confirmed");
    expect(s.confirmations).toBe(0); // terminal 3/3 remains in the captured diagnostics
    expect(s.history).toHaveLength(1);
  });

  it("threshold and required count remain configurable, with exact reasons for non-acceptance", () => {
    let s = emptyDecision();
    for (const p of [.971, .944, .914]) s = decide(s, raw(KICK, p), 0, { ...config, enterConfidence: .95 });
    expect(s.detected).toBeNull();
    expect(s.diagnostics).toMatchObject({ enterThreshold: .95, enterThresholdPassed: false, candidateCount: 0 });
    s = emptyDecision();
    for (const p of [.971, .944, .914]) s = decide(s, raw(KICK, p), 0, { ...config, confirmationCount: 4 });
    expect(s.detected).toBeNull();
    expect(s.diagnostics).toMatchObject({ candidateCount: 3, requiredCandidateCount: 4, decisionReason: "candidate_progress" });
  });

  it("an interrupted high-confidence sequence must rebuild consecutive evidence", () => {
    let s = decide(emptyDecision(), raw(), 0, config);
    s = decide(s, raw(), 250, config);
    s = decide(s, raw(KICK, .3), 500, config);
    expect(s.confirmations).toBe(0);
    expect(s.diagnostics?.decisionReason).toBe("candidate_reset_below_threshold");
    s = decide(s, raw(), 750, config);
    expect(s.detected).toBeNull(); expect(s.confirmations).toBe(1);
  });

  it("genuine class change restarts at 1 and explains which candidate was reset", () => {
    let s = decide(decide(emptyDecision(), raw(), 0, config), raw(), 250, config);
    s = decide(s, raw(SIT), 500, config);
    expect(s.diagnostics).toMatchObject({ previousCandidateAction: { index: KICK }, previousCandidateCount: 2,
      candidateAction: { index: SIT }, candidateCount: 1, decisionReason: "candidate_reset_class_changed" });
    expect(s.detected).toBeNull();
  });

  it("exact observed sit timing: preserves candidate through clapping release and accepts at 502.05", () => {
    let s = accepted(CLAP, 500000);
    const rows = [[500560, .829], [501050, .997], [501560, .996], [502050, .999], [502520, .970]];
    const counts = [0, 1, 2, 3, 0];
    const detected = [CLAP, CLAP, null, SIT, SIT];
    const reasons = ["current_action_releasing", "current_action_releasing", "released_current_action", "candidate_confirmed", "retaining_current_action"];
    rows.forEach(([now, probability], i) => {
      s = decide(s, raw(SIT, probability), now, config);
      expect(s.diagnostics?.candidateCount).toBe(counts[i]);
      expect(s.detected?.index ?? null).toBe(detected[i]);
      expect(s.diagnostics?.decisionReason).toBe(reasons[i]);
      if (i === 3) {
        expect(s.diagnostics?.cooldownActive).toBe(false);
        expect(s.diagnostics?.activeCooldowns).toEqual([{ action: { index: CLAP, label: "clapping" }, remainingMs: 10 }]);
      }
    });
    expect(s.history.map(e => e.index)).toEqual([SIT, CLAP]);
  });

  it("observed stand style: 87.9, 99.0, 98.7, 88.2 transitions directly after release", () => {
    let s = accepted();
    // No timings were supplied for stand; use an explicit representative 250 ms evaluation cadence.
    s = decide(s, raw(STAGGER, .931), 250, config);
    s = decide(s, raw(STAND, .879), 500, config);
    expect(s.diagnostics).toMatchObject({ candidateCount: 1, candidateReason: "candidate_reset_class_changed" });
    s = decide(s, raw(STAND, .990), 750, config);
    expect(s.detected?.index).toBe(CLAP); expect(s.confirmations).toBe(2);
    s = decide(s, raw(STAND, .987), 1000, config);
    expect(s.detected?.index).toBe(STAND);
    expect(s.diagnostics).toMatchObject({ candidateCount: 3, decisionReason: "transitioned_to_new_action" });
    s = decide(s, raw(STAND, .882), 1250, config);
    expect(s.detected?.index).toBe(STAND);
    s = decide(s, raw(PICK, .885), 1500, config);
    expect(s.detected?.index).toBe(STAND); expect(s.confirmations).toBe(1);
  });

  it("confirmed challenger waits for release delay; no flicker or automatic acceptance between evaluations", () => {
    let s = accepted();
    for (const now of [250, 500, 750]) s = decide(s, raw(SIT, .99), now, config);
    expect(s.detected?.index).toBe(CLAP);
    expect(s.diagnostics).toMatchObject({ candidateCount: 3, decisionReason: "current_action_releasing", releaseRemainingMs: 100 });
    s = decide(s, raw(SIT, .99), 850, config);
    expect(s.detected?.index).toBe(SIT);
    expect(s.diagnostics?.decisionReason).toBe("transitioned_to_new_action");
    expect(s.history).toHaveLength(2);
  });

  it("existing action releases at the delay boundary even when no candidate qualifies", () => {
    let s = accepted();
    s = decide(s, raw(SIT, .4), 250, config);
    s = decide(s, raw(SIT, .4), 849, config);
    expect(s.detected?.index).toBe(CLAP);
    expect(s.diagnostics?.releaseRemainingMs).toBe(1);
    s = decide(s, raw(SIT, .4), 850, config);
    expect(s.detected).toBeNull();
    expect(s.cooldowns[CLAP]).toBe(1350);
    expect(s.diagnostics?.decisionReason).toBe("released_current_action");
  });

  it("same-action cooldown prevents re-entry while preserving consecutive evidence", () => {
    let s = decide(accepted(KICK), null, 100, config);
    for (const now of [200, 300, 400]) s = decide(s, raw(KICK, .99), now, config);
    expect(s.detected).toBeNull();
    expect(s.diagnostics).toMatchObject({ candidateCount: 3, decisionReason: "blocked_by_cooldown",
      cooldownActive: true, cooldownRemainingMs: 200, cooldownAction: { index: KICK } });
    s = decide(s, raw(KICK, .99), 600, config);
    expect(s.detected?.index).toBe(KICK);
    expect(s.diagnostics?.decisionReason).toBe("candidate_confirmed");
  });

  it("cooldown never blocks an unrelated class", () => {
    let s = decide(accepted(CLAP), null, 100, config);
    for (const [now, p] of [[200, .971], [300, .944], [400, .914]]) s = decide(s, raw(KICK, p), now, config);
    expect(s.detected?.index).toBe(KICK);
    expect(s.cooldowns[CLAP]).toBe(600);
    expect(s.diagnostics?.cooldownActive).toBe(false);
  });

  it("overlapping cooldowns remain class-specific instead of overwriting an older deadline", () => {
    const c = { ...config, confirmationCount: 1, cooldownMs: 2000 };
    let s = decide(accepted(CLAP), null, 100, c);
    s = decide(s, raw(SIT), 200, c);
    s = decide(s, null, 300, c);
    expect(s.cooldowns).toEqual({ [CLAP]: 2100, [SIT]: 2300 });
    s = decide(s, raw(CLAP), 400, c);
    expect(s.detected).toBeNull(); expect(s.diagnostics?.cooldownRemainingMs).toBe(1700);
  });

  it("invalid input with no detected action never creates a global cooldown (kick regression)", () => {
    let s = decide(emptyDecision(), null, 154950, config, "Latest model timestep missing");
    for (const [now, p] of [[155050, .971], [155550, .944], [155810, .914]]) s = decide(s, raw(KICK, p), now, config);
    expect(s.detected?.index).toBe(KICK);
    expect(s.diagnostics?.lastReset).toEqual({ atMs: 154950, reason: "Latest model timestep missing" });
  });

  it("intervening invalid input resets the candidate, and the next inference explains that reset", () => {
    let s = decide(emptyDecision(), raw(KICK, .971), 155050, config);
    s = decide(s, null, 155300, config, "No valid body");
    s = decide(s, raw(KICK, .944), 155550, config);
    expect(s.confirmations).toBe(1);
    expect(s.diagnostics?.lastReset).toEqual({ atMs: 155300, reason: "No valid body" });
    s = decide(s, raw(KICK, .914), 155810, config);
    expect(s.detected).toBeNull(); expect(s.confirmations).toBe(2);
  });

  it("repeated invalid input does not restart the released action's cooldown", () => {
    let s = decide(accepted(), null, 100, config);
    s = decide(s, null, 350, config);
    expect(s.cooldowns[CLAP]).toBe(600);
    s = decide(s, null, 650, config);
    expect(s.cooldowns).toEqual({});
  });

  it("retain versus enter: new candidates need enter; recovery retains current and clears challenger", () => {
    let s = accepted();
    s = decide(s, raw(CLAP, .70), 100, config);
    expect(s.diagnostics?.decisionReason).toBe("retaining_current_action");
    s = decide(s, raw(SIT, .80), 200, config);
    expect(s.confirmations).toBe(0); expect(s.diagnostics?.enterThresholdPassed).toBe(false);
    s = decide(s, raw(SIT, .90), 450, config);
    expect(s.confirmations).toBe(1);
    s = decide(s, raw(CLAP, .65), 700, config);
    expect(s.belowSinceMs).toBeNull(); expect(s.candidate).toBeNull(); expect(s.confirmations).toBe(0);
    expect(s.diagnostics?.retainThresholdPassed).toBe(true);
    s = decide(s, raw(SIT, .85), 900, config);
    expect(s.confirmations).toBe(1); expect(s.diagnostics?.releaseRemainingMs).toBe(600);
  });

  it("timers use supplied monotonic evaluation time, not overlapping input-window timestamps", () => {
    let s = accepted(CLAP, 10000);
    s = decide(s, raw(SIT, .99, 999999), 10250, config);
    s = decide(s, raw(SIT, .99, 0), 10500, config);
    s = decide(s, raw(SIT, .99, 0), 10750, config);
    expect(s.detected?.index).toBe(CLAP);
    expect(s.diagnostics?.releaseRemainingMs).toBe(100);
    s = decide(s, raw(SIT, .99, 0), 10850, config);
    expect(s.detected?.index).toBe(SIT); expect(s.diagnostics?.evaluatedAtMs).toBe(10850);
  });

  it("diagnostic snapshots and original state do not mutate on later decisions", () => {
    let s = decide(emptyDecision(), raw(), 0, config);
    const first = s, snapshot = structuredClone(s);
    s = decide(s, raw(), 250, config);
    s = decide(s, raw(), 500, config);
    expect(s.diagnostics?.candidateCount).toBe(3);
    expect(first).toEqual(snapshot);
  });

  it("history logs accepted transitions only and remains bounded", () => {
    let s = emptyDecision();
    const c = { ...config, confirmationCount: 1, cooldownMs: 0 };
    for (let i = 0; i < 40; i++) {
      s = decide(s, null, i * 1000, c);
      s = decide(s, raw(i % 17), i * 1000, c);
      s = decide(s, raw(i % 17), i * 1000 + 250, c);
    }
    expect(s.history).toHaveLength(20);
    expect(s.history[0].timestampMs).toBe(39000);
  });

  it("rejects invalid tuning values", () => {
    expect(() => validateDecisionSettings({ ...config, retainConfidence: 0.99 })).toThrow();
    expect(() => validateDecisionSettings({ ...config, confirmationCount: 1.5 })).toThrow();
    expect(() => validateDecisionSettings({ ...config, releaseMs: NaN })).toThrow();
  });
});

describe("responsive default settings (diagnostic phase)", () => {
  it("are the documented values and valid", () => {
    expect(DEFAULT_DECISION_SETTINGS).toEqual({ enterConfidence: 0.6, retainConfidence: 0.5, confirmationCount: 1, releaseMs: 200, cooldownMs: 100 });
    expect(() => validateDecisionSettings(DEFAULT_DECISION_SETTINGS)).not.toThrow();
  });
  it("accept a confident class on the FIRST prediction (no confirmation wait)", () => {
    const s = decide(emptyDecision(), raw(CLAP, 0.7), 0, DEFAULT_DECISION_SETTINGS);
    expect(s.detected?.index).toBe(CLAP);
  });
});
