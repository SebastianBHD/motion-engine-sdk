/**
 * Deterministic, configurable no_gesture selection (Hand Gestures V1). The manifest keeps ALL eligible
 * no_gesture candidates; this only chooses which rows a training/evaluation SELECTION uses.
 *
 * Per split:
 *   budget     = configured rule (default: round(multiple × median eligible count of the 16 gesture classes))
 *   dedicated  = all eligible dedicated_no_gesture rows (or a user-first capped subset)
 *   secondary  = budget − |dedicated| rows, drawn USER-FIRST:
 *                round r = 0, 1, …: every user that still has candidates gives ONE row, users visited in
 *                hash(seed, r, user) order, until the budget is met — so prolific users cannot dominate;
 *                inside a user, rows interleave that user's source gesture classes (stratification), each
 *                class's rows in hash(seed, sampleId) order.
 * All ordering keys are SHA-256 of the seed and stable ids: identical inputs + config ⇒ identical rows.
 */
import { createHash } from "node:crypto";
import type { HagridSplit, Provenance } from "./hagridV1Policy";

export type NoGestureSamplingConfig = {
  name: string;
  seed: number;
  budget: { kind: "gestureMedianMultiple"; multiple: number } | { kind: "absolute"; perSplit: Record<HagridSplit, number> };
  dedicated: { policy: "all" } | { policy: "cap"; cap: number };
  secondary: { order: "userFirst"; stratifyBySourceClass: boolean };
};

export const DEFAULT_NO_GESTURE_SAMPLING: NoGestureSamplingConfig = Object.freeze({
  name: "default-v1",
  seed: 20261004,
  budget: { kind: "gestureMedianMultiple", multiple: 1 },
  dedicated: { policy: "all" },
  secondary: { order: "userFirst", stratifyBySourceClass: true },
}) as NoGestureSamplingConfig;

export type NoGestureCandidate = { row: number; sampleId: string; userId: string; sourceClass: string; provenance: Provenance };

const key = (...parts: (string | number)[]) => createHash("sha256").update(parts.join("\u0000")).digest("hex");

export function noGestureBudget(config: NoGestureSamplingConfig, split: HagridSplit, gestureClassCounts: readonly number[]): number {
  if (config.budget.kind === "absolute") return config.budget.perSplit[split];
  const s = [...gestureClassCounts].sort((a, b) => a - b);
  if (s.length === 0) return 0;
  const mid = s.length >> 1;
  const median = s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  return Math.round(config.budget.multiple * median);
}

/** User-first draw of `budget` rows from `pool`. */
export function userFirstDraw(pool: readonly NoGestureCandidate[], budget: number, seed: number, stratify: boolean): NoGestureCandidate[] {
  if (budget >= pool.length) return [...pool];
  const group = <K>(items: readonly NoGestureCandidate[], by: (c: NoGestureCandidate) => K) => {
    const m = new Map<K, NoGestureCandidate[]>();
    for (const c of items) {
      const list = m.get(by(c));
      if (list) list.push(c);
      else m.set(by(c), [c]);
    }
    return m;
  };
  const sortByKey = <T>(items: T[], k: (t: T) => string): T[] =>
    items.map((t) => ({ t, k: k(t) })).sort((a, b) => (a.k < b.k ? -1 : a.k > b.k ? 1 : 0)).map((x) => x.t);
  const rowKey = (c: NoGestureCandidate) => key(seed, "row", c.sampleId);
  const queues = new Map<string, NoGestureCandidate[]>();
  for (const [user, rows] of group(pool, (c) => c.userId)) {
    if (!stratify) {
      queues.set(user, sortByKey(rows, rowKey));
      continue;
    }
    const byClass = group(rows, (c) => c.sourceClass);
    const classes = sortByKey([...byClass.keys()], (c) => key(seed, "class", user, c));
    const lists = classes.map((c) => sortByKey(byClass.get(c)!, rowKey));
    const q: NoGestureCandidate[] = [];
    for (let i = 0; q.length < rows.length; i++) for (const l of lists) if (i < l.length) q.push(l[i]);
    queues.set(user, q);
  }
  const out: NoGestureCandidate[] = [];
  for (let round = 0; out.length < budget; round++) {
    const users = sortByKey([...queues.keys()].filter((u) => queues.get(u)!.length > round), (u) => key(seed, "round", round, u));
    for (const u of users) {
      if (out.length >= budget) break;
      out.push(queues.get(u)![round]);
    }
  }
  return out;
}

export type NoGestureSelection = {
  budget: number;
  dedicatedSelected: number;
  secondaryBudget: number;
  secondarySelected: number;
  rows: number[];
};

/** Selected no_gesture rows of one split (sorted ascending). */
export function selectNoGesture(config: NoGestureSamplingConfig, split: HagridSplit, candidates: readonly NoGestureCandidate[], gestureClassCounts: readonly number[]): NoGestureSelection {
  const budget = noGestureBudget(config, split, gestureClassCounts);
  const dedicatedPool = candidates.filter((c) => c.provenance === "dedicated_no_gesture");
  const secondaryPool = candidates.filter((c) => c.provenance === "secondary_no_gesture");
  const dedicated = config.dedicated.policy === "all"
    ? dedicatedPool
    : userFirstDraw(dedicatedPool, Math.min(config.dedicated.cap, budget), config.seed, false);
  const secondaryBudget = Math.max(0, budget - dedicated.length);
  const secondary = userFirstDraw(secondaryPool, secondaryBudget, config.seed, config.secondary.stratifyBySourceClass);
  return {
    budget,
    dedicatedSelected: dedicated.length,
    secondaryBudget,
    secondarySelected: secondary.length,
    rows: [...dedicated, ...secondary].map((c) => c.row).sort((a, b) => a - b),
  };
}
