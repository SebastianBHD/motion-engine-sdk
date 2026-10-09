"""Body Actions V1 freeze — ACCEPTANCE TEST: can missingness alone predict the class?

A padding-only classifier (no coordinates) sees the model-visible missingness of a window:
(leading missing steps, trailing missing steps, internal missing steps) — "missing" = padding (None) or a
source frame without the selected body. It predicts the majority training class of that cell.
Fit on TRAIN subjects, scored on VALIDATION subjects. Test subjects are never used.

Policies compared:
  previous   deterministic end-aligned windows for every split (the design proposal)
  placement  training: random placement of the whole available clip (padding AMOUNT unchanged)
  truncation training: V ~ U{15..30}, capped by the recording; random phase/crop/placement
  final      training: the frozen policy (window_policy.RecordingBalancedSampler: class-independent V with
             same-class re-assignment)
Usage: python3 research/body-actions/dataset/padding_baseline.py [frame_flags.jsonl.gz]
"""
import gzip
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../training"))
import window_policy as wp  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "tmp/ntu_investigation/body_actions/frame_flags.jsonl.gz"
TRAIN = {1, 5, 8, 14, 15, 16, 17, 18, 25, 27, 28, 31, 34, 35, 38}
VAL = {2, 4, 9, 13, 19}
DRAWS_PER_RECORDING = 20
SEED = 20260929

rows = [json.loads(l) for l in gzip.open(SRC, "rt")]
recs = [r for r in rows if r["status"] == "selected" and wp.usable_eval_plans(r["flags"])]
actions = sorted({r["A"] for r in recs})
for r in recs:
    r["label"] = actions.index(r["A"])
train = [r for r in recs if r["P"] in TRAIN]
val = [r for r in recs if r["P"] in VAL]
chance = 1 / len(actions)


def pattern(plan, flags):
    miss = [k is None or flags[k] == "0" for k in plan]
    lead = next((i for i, m in enumerate(miss) if not m), len(miss))
    trail = next((i for i, m in enumerate(reversed(miss)) if not m), len(miss))
    return lead, trail, sum(miss) - lead - trail if lead < len(miss) else 0


def fit(samples):
    cells = defaultdict(Counter)
    overall = Counter()
    for key, y in samples:
        cells[key][y] += 1
        overall[y] += 1
    top = overall.most_common(1)[0][0]
    return lambda key: cells[key].most_common(1)[0][0] if key in cells else top


def score(model, samples):
    return sum(model(k) == y for k, y in samples) / len(samples)


def deterministic(records):
    return [(pattern(p, r["flags"]), r["label"]) for r in records for p in wp.usable_eval_plans(r["flags"])]


def per_recording_deterministic(records):  # the previous analysis: one (end-aligned) window per recording
    return [(pattern(wp.usable_eval_plans(r["flags"])[0], r["flags"]), r["label"]) for r in records]


def draws(records, policy, seed):
    rng = random.Random(seed)
    out = []
    if policy == "final":
        s = wp.RecordingBalancedSampler(records, rng)
        for _ in range(DRAWS_PER_RECORDING * len(records)):
            i, plan = s.draw()
            out.append((pattern(plan, records[i]["flags"]), records[i]["label"]))
        return out
    for _ in range(DRAWS_PER_RECORDING * len(records)):
        r = records[rng.randrange(len(records))]
        n, cap = len(r["flags"]), wp.capacity(len(r["flags"]))
        for _ in range(wp.MAX_DRAWS):
            v = cap if policy == "placement" else min(rng.randint(wp.MIN_VISIBLE, wp.T), cap)
            plan = wp.random_plan(rng, n, v)
            if wp.is_usable(plan, r["flags"]):
                break
        out.append((pattern(plan, r["flags"]), r["label"]))
    return out


print(f"recordings: train {len(train)}, validation {len(val)}; classes {len(actions)}; chance {100 * chance:.2f}%; "
      f"validation majority {100 * max(Counter(r['label'] for r in val).values()) / len(val):.2f}%")
results = {}
m = fit(per_recording_deterministic(train))
results["previous (per recording, end-aligned)"] = (score(m, per_recording_deterministic(val)), None)
m = fit(deterministic(train))
results["previous (all deterministic windows)"] = (score(m, deterministic(val)), None)
for policy in ("placement", "truncation", "final"):
    m = fit(draws(train, policy, SEED))
    results[f"{policy} (train draws → val draws)"] = (score(m, draws(val, policy, SEED + 1)), score(m, deterministic(val)))
for name, (a, b) in results.items():
    extra = "" if b is None else f" | → deterministic val windows {100 * b:.2f}%"
    print(f"  {name:45s} {100 * a:6.2f}%{extra}")

# recording weights and class frequencies under the final sampler (train subjects)
rng = random.Random(SEED)
s = wp.RecordingBalancedSampler(train, rng)
hits = Counter()
visible = Counter()
n_draws = 200 * len(train)
for _ in range(n_draws):
    i, plan = s.draw()
    hits[i] += 1
    visible[sum(k is not None for k in plan)] += 1
expected = n_draws / len(train)
w = [hits[i] / expected for i in range(len(train))]
short = [wi for wi, r in zip(w, train) if len(r["flags"]) < wp.SPAN]
long_ = [wi for wi, r in zip(w, train) if len(r["flags"]) >= wp.SPAN]
cls = Counter()
for i, c in hits.items():
    cls[train[i]["label"]] += c
print(f"\nfinal sampler, {n_draws} train draws: relative recording weight (1 = equal) p5/p50/p95 "
      f"{sorted(w)[len(w) // 20]:.2f}/{sorted(w)[len(w) // 2]:.2f}/{sorted(w)[19 * len(w) // 20]:.2f}; "
      f"short recordings mean {sum(short) / len(short):.2f}, full-span recordings mean {sum(long_) / len(long_):.2f}")
print("  class share of draws %:", " ".join(f"{actions[c]}:{100 * cls[c] / n_draws:.2f}" for c in sorted(cls)))
print("  visible steps distribution %:", " ".join(f"{v}:{100 * visible[v] / n_draws:.1f}" for v in sorted(visible)))
json.dump({k: v for k, v in results.items()}, open(os.path.join(os.path.dirname(SRC), "padding_baseline.json"), "w"), indent=1)
