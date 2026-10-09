"""Body Actions V1 design — subject split proposal, exclusions, balance, non-neural distinguishability.

Official NTU RGB+D 60 cross-subject protocol (Shahroudy et al., CVPR 2016, §3.2.1): training subjects
1 2 4 5 8 9 13 14 15 16 17 18 19 25 27 28 31 34 35 38; the other 20 are test subjects.
Validation is carved out of the OFFICIAL TRAINING subjects only (test subjects are never used for design).

Usage: python3 research/body-actions/dataset/propose_split.py [tmp/ntu_investigation/body_actions]
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from body_actions_lib import WINDOW, exclusion, load_rows, search_validation_subjects  # noqa: E402

DIR = sys.argv[1] if len(sys.argv) > 1 else "tmp/ntu_investigation/body_actions"
ROWS = load_rows(f"{DIR}/recordings.jsonl.gz")
for r in ROWS:
    r["exclusion"] = exclusion(r)
usable = [r for r in ROWS if r["exclusion"] is None]
print("exclusions:", dict(Counter(r["exclusion"] for r in ROWS if r["exclusion"])), "| usable", len(usable), "of", len(ROWS))

split = search_validation_subjects(usable)
TRAIN, VAL, TEST = split["train"], split["validation"], split["test"]
print(f"\nvalidation subjects {VAL}: {100 * split['validationShare']:.1f}% of official-train usable recordings, "
      f"{split['validationSetups']} of {split['setups']} setups")
print("train", TRAIN)
print("val  ", VAL)
print("test ", TEST)
s_tr, s_va, s_te = set(TRAIN), set(VAL), set(TEST)
print("disjoint: train∩val =", s_tr & s_va, " train∩test =", s_tr & s_te, " val∩test =", s_va & s_te,
      " union = all 40:", s_tr | s_va | s_te == set(range(1, 41)))

split_of = {**{p: "train" for p in TRAIN}, **{p: "validation" for p in VAL}, **{p: "test" for p in TEST}}
counts = defaultdict(Counter)
for r in usable:
    counts[r["A"]][split_of[r["P"]]] += 1
print("\nper action usable recordings train / validation / test  (train windows: sliding hop 5, ≥ 1 per recording)")
for a in sorted(counts):
    c = counts[a]
    win = sum(max(1, r["windows"][WINDOW["key"]]["slidesUsable"]) for r in usable if r["A"] == a and split_of[r["P"]] == "train")
    print(f"  A{a:03d}  {c['train']:4d} / {c['validation']:3d} / {c['test']:4d}   train windows {win}")
tot = Counter()
for c in counts.values():
    tot.update(c)
print("  total", dict(tot))

# ---- non-neural distinguishability: nearest class centroid, fit on TRAIN subjects, scored on VALIDATION ----
idx = json.load(open(f"{DIR}/features.index.json"))
X = np.fromfile(f"{DIR}/features.f32", dtype=np.float32).reshape(-1, idx["dim"])
meta = idx["rows"]
tr = np.array([split_of[m["P"]] == "train" for m in meta])
va = np.array([split_of[m["P"]] == "validation" for m in meta])
y = np.array([m["A"] for m in meta])
acts = sorted(set(y))
cent = np.stack([X[tr & (y == a)].mean(0) for a in acts])
pred = np.array(acts)[np.argmin(((X[va][:, None, :] - cent[None]) ** 2).sum(-1), axis=1)]
print(f"\nnearest-centroid (complete sequence → 20 steps, V1-normalized), train→validation accuracy "
      f"{100 * np.mean(pred == y[va]):.1f}% (chance {100 / len(acts):.1f}%)")
conf = Counter(zip(y[va], pred))
per = {a: conf[(a, a)] / sum(v for (t, _), v in conf.items() if t == a) for a in acts}
print("  per-action accuracy:", " ".join(f"A{a:03d}:{100 * per[a]:.0f}" for a in acts))
pairs = Counter()
for (t, p), v in conf.items():
    if t != p:
        pairs[tuple(sorted((t, p)))] += v
print("  most confused pairs (validation, both directions):", [(f"A{a:03d}-A{b:03d}", v) for (a, b), v in pairs.most_common(12)])

hf = np.array([h for _, _, h in idx["hfAll"] if h is not None])
print(f"\naliasing risk for a 15 Hz model rate (stride 2): wrist/ankle energy above 7.5 Hz, pooled over axes — "
      f"share p50 {100 * np.percentile(hf[:, 0], 50):.2f}% p99 {100 * np.percentile(hf[:, 0], 99):.2f}% | RMS per axis p50 {np.percentile(hf[:, 1], 50):.1f} mm p99 {np.percentile(hf[:, 1], 99):.1f} mm")
by = defaultdict(list)
for _, a, h in idx["hfAll"]:
    if h is not None:
        by[a].append(h[0])
print("  share p99 by action (%):", " ".join(f"A{a:03d}:{100 * np.percentile(v, 99):.1f}" for a, v in sorted(by.items())))
