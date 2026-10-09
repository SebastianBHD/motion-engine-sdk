import type { RankedAction, RawPrediction } from "./prediction";
export type DecisionSettings = { enterConfidence: number; retainConfidence: number; confirmationCount: number; releaseMs: number; cooldownMs: number };
/**
 * Responsive live-evaluation defaults (diagnostic phase). They govern ONLY the accepted action; the raw model
 * prediction is published on every inference regardless. Not calibrated on validation/test or an unknown-action dataset.
 */
export const DEFAULT_DECISION_SETTINGS: DecisionSettings = { enterConfidence: 0.6, retainConfidence: 0.5, confirmationCount: 1, releaseMs: 200, cooldownMs: 100 };
/** The earlier, conservative defaults (kept as a reference preset and for the policy tests). */
export const CONSERVATIVE_DECISION_SETTINGS: DecisionSettings = { enterConfidence: 0.85, retainConfidence: 0.65, confirmationCount: 3, releaseMs: 600, cooldownMs: 500 };
export type DetectedAction = RankedAction | null;
export type ActionHistoryEntry = RankedAction & { timestampMs: number };
type ActionIdentity = Pick<RankedAction, "index" | "label">;
export type DecisionReset = { atMs: number; reason: string };
export type CandidateReason = "candidate_started" | "candidate_progress" | "candidate_reset_class_changed" | "candidate_reset_below_threshold" | "below_enter_threshold" | "no_candidate";
export type DecisionReason = CandidateReason | "candidate_confirmed" | "retaining_current_action" | "current_action_releasing" | "blocked_by_cooldown" | "released_current_action" | "transitioned_to_new_action" | "input_invalidated";
export type DecisionDiagnostics = {
  /** Monotonic evaluation clock supplied by the runtime; NOT the input-window timestamp. */
  evaluatedAtMs: number;
  rawTop1: RankedAction | null;
  detectedAction: RankedAction | null;
  /** Previously detected class, with its probability in THIS evaluation. */
  previousAction: RankedAction | null;
  previousCandidateAction: ActionIdentity | null;
  previousCandidateCount: number;
  candidateAction: ActionIdentity | null;
  /** Includes the confirming N/N evaluation even though pending state clears on acceptance. */
  candidateCount: number;
  requiredCandidateCount: number;
  enterThreshold: number;
  enterThresholdPassed: boolean;
  retainThreshold: number;
  retainThresholdPassed: boolean | null;
  releaseActive: boolean;
  releaseRemainingMs: number;
  /** Whether the RAW TOP class is cooling down (other classes' cooldowns do not block it). */
  cooldownActive: boolean;
  cooldownRemainingMs: number;
  cooldownAction: ActionIdentity | null;
  activeCooldowns: { action: ActionIdentity; remainingMs: number }[];
  decisionReason: DecisionReason;
  candidateReason: CandidateReason;
  lastReset: DecisionReset | null;
};
export type DecisionState = {
  detected: DetectedAction; candidate: number | null; confirmations: number;
  belowSinceMs: number | null;
  /** Per-class re-entry deadlines. Bounded by the model's 17 classes; expired entries are removed. */
  cooldowns: Record<number, number>;
  history: ActionHistoryEntry[];
  diagnostics: DecisionDiagnostics | null;
  lastReset: DecisionReset | null;
};
export const emptyDecision = (lastReset: DecisionReset | null = null): DecisionState => ({
  detected: null, candidate: null, confirmations: 0, belowSinceMs: null, cooldowns: {}, history: [], diagnostics: null, lastReset,
});
export function validateDecisionSettings(s: DecisionSettings): void {
  if (![s.enterConfidence, s.retainConfidence, s.confirmationCount, s.releaseMs, s.cooldownMs].every(Number.isFinite)
    || s.enterConfidence < 0 || s.enterConfidence > 1 || s.retainConfidence < 0 || s.retainConfidence > s.enterConfidence
    || !Number.isInteger(s.confirmationCount) || s.confirmationCount < 1 || s.confirmationCount > 20
    || s.releaseMs < 0 || s.releaseMs > 5000 || s.cooldownMs < 0 || s.cooldownMs > 5000) throw new Error("Invalid decision settings");
}

/**
 * One step per completed prediction, using the runtime's monotonic completion clock for timers.
 * A challenger accumulates while the current action releases; acceptance requires BOTH N confirmations
 * and release completion. Cooldown delays only the released class's re-entry, never unrelated classes.
 * Missing input clears evidence immediately, but only an actually released action starts a cooldown.
 */
export function decide(previous: DecisionState, raw: RawPrediction | null, now: number, config: DecisionSettings, invalidReason = "missing_or_invalid_input"): DecisionState {
  const s: DecisionState = { ...previous, cooldowns: Object.fromEntries(Object.entries(previous.cooldowns).filter(([, until]) => until > now)) };
  const top = raw?.ranked[0] ?? null;
  const current = previous.detected ? (raw?.ranked.find(x => x.index === previous.detected!.index) ?? previous.detected) : null;
  const identity = (index: number | null): ActionIdentity | null => {
    if (index === null) return null;
    const action = raw?.ranked.find(x => x.index === index) ?? (previous.detected?.index === index ? previous.detected : null);
    return action ? { index, label: action.label } : { index, label: String(index) };
  };
  const enterPassed = !!top && top.probability >= config.enterConfidence;
  const retainPassed = raw && current ? current.probability >= config.retainConfidence : null;
  let releaseRemainingMs = 0;
  let candidateReason: CandidateReason = "no_candidate";
  // Keep terminal confirmation visible in diagnostics after pending state is cleared.
  let candidateAction: ActionIdentity | null = null;
  let candidateCount = 0;
  const finish = (reason: DecisionReason): DecisionState => {
    const cooldownRemainingMs = top ? Math.max(0, (s.cooldowns[top.index] ?? 0) - now) : 0;
    s.diagnostics = {
      evaluatedAtMs: now, rawTop1: top ? { ...top } : null,
      detectedAction: s.detected ? { ...s.detected } : null,
      previousAction: current ? { ...current } : null,
      previousCandidateAction: identity(previous.candidate), previousCandidateCount: previous.confirmations,
      candidateAction, candidateCount, requiredCandidateCount: config.confirmationCount,
      enterThreshold: config.enterConfidence, enterThresholdPassed: enterPassed,
      retainThreshold: config.retainConfidence, retainThresholdPassed: retainPassed,
      releaseActive: releaseRemainingMs > 0, releaseRemainingMs,
      cooldownActive: cooldownRemainingMs > 0, cooldownRemainingMs,
      cooldownAction: cooldownRemainingMs > 0 && top ? identity(top.index) : null,
      activeCooldowns: Object.entries(s.cooldowns).map(([index, until]) => ({ action: identity(Number(index))!, remainingMs: until - now })),
      decisionReason: reason, candidateReason, lastReset: s.lastReset ? { ...s.lastReset } : null,
    };
    return s;
  };
  const release = () => {
    if (s.detected && config.cooldownMs > 0) s.cooldowns[s.detected.index] = now + config.cooldownMs;
    s.detected = null;
    s.belowSinceMs = null;
  };
  if (!raw || !top) {
    release();
    s.candidate = null;
    s.confirmations = 0;
    s.lastReset = { atMs: now, reason: invalidReason };
    return finish("input_invalidated");
  }
  s.detected = current;
  if (retainPassed) {
    s.belowSinceMs = null;
    s.candidate = null;
    s.confirmations = 0;
    return finish("retaining_current_action");
  }

  // Count qualifying challengers BEFORE examining release/cooldown. Neither timer erases this evidence.
  if (enterPassed && top.index !== current?.index) {
    candidateReason = previous.candidate === top.index ? "candidate_progress"
      : previous.candidate === null ? "candidate_started" : "candidate_reset_class_changed";
    s.confirmations = Math.min(config.confirmationCount, previous.candidate === top.index ? previous.confirmations + 1 : 1);
    s.candidate = top.index;
  } else {
    candidateReason = previous.candidate !== null ? "candidate_reset_below_threshold" : "below_enter_threshold";
    s.candidate = null;
    s.confirmations = 0;
  }
  candidateAction = identity(s.candidate);
  candidateCount = s.confirmations;

  let released = false;
  if (current) {
    s.belowSinceMs ??= now;
    releaseRemainingMs = Math.max(0, config.releaseMs - (now - s.belowSinceMs));
    if (releaseRemainingMs > 0) return finish("current_action_releasing");
    release();
    released = true;
  }
  const cooling = now < (s.cooldowns[top.index] ?? 0);
  if (s.candidate !== null && !cooling && s.confirmations >= config.confirmationCount) {
    s.detected = { ...top };
    s.history = [{ ...top, timestampMs: now }, ...s.history].slice(0, 20);
    s.candidate = null;
    s.confirmations = 0;
    return finish(released ? "transitioned_to_new_action" : "candidate_confirmed");
  }
  if (s.candidate !== null && cooling) return finish("blocked_by_cooldown");
  return finish(released ? "released_current_action" : candidateReason);
}
