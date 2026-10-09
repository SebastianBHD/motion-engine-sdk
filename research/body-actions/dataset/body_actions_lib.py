"""Shared Body Actions V1 (PROVISIONAL) policy: exclusion reasons and the subject split search.

Single source for propose_split.py and build_manifests.py. Inputs are the per-recording rows of
analyze-candidates.ts (recordings.jsonl.gz); nothing here reads or writes the NTU dataset.
"""
import gzip
import itertools
import json
from collections import Counter, defaultdict

# Official NTU RGB+D 60 cross-subject protocol (Shahroudy et al., CVPR 2016, §3.2.1).
OFFICIAL_TRAIN_SUBJECTS = [1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38]
OFFICIAL_TEST_SUBJECTS = [p for p in range(1, 41) if p not in OFFICIAL_TRAIN_SUBJECTS]

WINDOW = {"key": "W30s2", "length": 30, "stride": 2}      # proposed temporal spec
MIN_OBSERVED_FRACTION = 0.5
VAL_TARGET = 0.20

EXCLUSION_REASONS = {
    "emptyRecording": "no body in any frame (adapter status noBody)",
    "noPlausibleBody": "only implausible Kinect bodies (adapter status noPlausibleBody)",
    "ambiguousPerformer:multiplePersonLikeBodies": "≥ 2 overlapping person-like bodies",
    "ambiguousPerformer:noPersonLikeBody": "≥ 2 plausible bodies, none person-like",
    "ambiguousPerformer:sequentialIdentities": "performer identity changes id (not stitched in adapter V1)",
    "insufficientObservedFrames": f"selected performer observed in < {int(100 * MIN_OBSERVED_FRACTION)} % of frames",
    "tooShortForWindow": "fewer real window steps than Preprocessing V1's 50 % scale-sample rule can ever accept",
    "preprocessingUnusable:insufficientScaleSamples": "no window passes Preprocessing V1 (shoulder-width scale rule)",
}


def load_rows(path):
    return [json.loads(line) for line in gzip.open(path, "rt")]


def exclusion(r):
    """Machine-readable exclusion reason for one recording, or None if usable."""
    if r["status"] == "noBody":
        return "emptyRecording"
    if r["status"] == "noPlausibleBody":
        return "noPlausibleBody"
    if r["status"] == "ambiguous":
        return f"ambiguousPerformer:{r['ambiguity']}"
    if r["observed"] < MIN_OBSERVED_FRACTION * r["frames"]:
        return "insufficientObservedFrames"
    w = r["windows"][WINDOW["key"]]
    if w["centerUsable"] or w["slidesUsable"] > 0:
        return None
    real_steps = -(-r["frames"] // WINDOW["stride"])  # ceil
    if real_steps < -(-WINDOW["length"] // 2):
        return "tooShortForWindow"
    return "preprocessingUnusable:insufficientScaleSamples"


def search_validation_subjects(usable_rows):
    """Deterministic: among combinations (3–6 subjects) of OFFICIAL TRAINING subjects that leave every
    setup in training, pick the one whose usable-recording share is closest to VAL_TARGET, then the one
    covering most setups, then fewest subjects, then lexicographically smallest."""
    per_subject = Counter(r["P"] for r in usable_rows)
    setups_of = defaultdict(set)
    for r in usable_rows:
        setups_of[r["P"]].add(r["S"])
    total = sum(per_subject[p] for p in OFFICIAL_TRAIN_SUBJECTS)
    all_setups = {r["S"] for r in usable_rows}
    best = None
    for k in range(3, 7):
        for combo in itertools.combinations(OFFICIAL_TRAIN_SUBJECTS, k):
            rest = [p for p in OFFICIAL_TRAIN_SUBJECTS if p not in combo]
            if set().union(*(setups_of[p] for p in rest)) != all_setups:
                continue
            frac = sum(per_subject[p] for p in combo) / total
            val_setups = len(set().union(*(setups_of[p] for p in combo)))
            key = (round(abs(frac - VAL_TARGET), 3), -val_setups, k, combo)
            if best is None or key < best[0]:
                best = (key, sorted(combo), frac, val_setups)
    val = best[1]
    train = sorted(p for p in OFFICIAL_TRAIN_SUBJECTS if p not in val)
    test = sorted(OFFICIAL_TEST_SUBJECTS)
    check_disjoint(train, val, test)
    return {"train": train, "validation": val, "test": test, "validationShare": best[2], "validationSetups": best[3],
            "setups": len(all_setups)}


def check_disjoint(train, val, test):
    tr, va, te = set(train), set(val), set(test)
    assert not tr & va and not tr & te and not va & te, "subject overlap between splits"
    assert tr | va | te == set(range(1, 41)), "every NTU subject must belong to exactly one split"
