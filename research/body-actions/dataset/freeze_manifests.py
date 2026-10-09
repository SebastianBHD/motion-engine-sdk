"""FREEZE Body Actions V1: write research/body-actions/manifests/ from the frozen policy and verify it.

Inputs : tmp/ntu_investigation/body_actions/frame_flags.jsonl.gz (export-frame-flags.ts; production adapter
         + unchanged Preprocessing V1), the local NTU folder (existence check only; never modified).
Outputs: actions.json, train.txt, validation.txt, test.txt, excluded.json, statistics.json, dataset-config.json,
         README.md — deterministic bytes (no timestamps other than the fixed FROZEN_ON).
Test discipline: the test manifest is produced mechanically; no test-set classification is run anywhere.

Usage: python3 research/body-actions/dataset/freeze_manifests.py [frame_flags.jsonl.gz] [ntuDir] [outDir]
"""
import filecmp
import gzip
import json
import os
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../training"))
import window_policy as wp  # noqa: E402

FLAGS = sys.argv[1] if len(sys.argv) > 1 else "tmp/ntu_investigation/body_actions/frame_flags.jsonl.gz"
NTU_DIR = sys.argv[2] if len(sys.argv) > 2 else "nturgb+d_skeletons"
OUT = sys.argv[3] if len(sys.argv) > 3 else "research/body-actions/manifests"
FROZEN_ON = "2026-09-29"
SAMPLER_SEED = 20260929

# Class index = rank of the NTU action id (ascending). Names from the NTU paper (humans only).
ACTIONS = [(6, "pick up"), (7, "throw"), (8, "sit down"), (9, "stand up"), (10, "clapping"), (22, "cheer up"),
           (23, "hand waving"), (24, "kicking something"), (26, "hopping"), (27, "jump up"), (31, "point to something"),
           (35, "nod head / bow"), (38, "salute"), (39, "put palms together"), (40, "cross hands in front"),
           (42, "staggering"), (43, "falling down")]
POSTPONED = [(5, "drop", "object-dependent"),
             (34, "rub two hands", "fine hand/palm motion; better suited to the future hand model"),
             (36, "shake head", "head rotation cannot be represented by one head point")]
SPLITS = {
    "train": [1, 5, 8, 14, 15, 16, 17, 18, 25, 27, 28, 31, 34, 35, 38],
    "validation": [2, 4, 9, 13, 19],
    "test": [3, 6, 7, 10, 11, 12, 20, 21, 22, 23, 24, 26, 29, 30, 32, 33, 36, 37, 39, 40],
}
OFFICIAL_TRAIN = [1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38]
VIEW = {(1, 1): "45deg", (1, 2): "45deg", (2, 1): "profile", (3, 2): "profile", (2, 2): "front", (3, 1): "front"}
MIN_OBSERVED_FRACTION = 0.5
REASONS = {
    "emptyRecording": "no body in any frame (adapter status noBody)",
    "noPlausiblePerformer": "only implausible Kinect bodies (adapter status noPlausibleBody)",
    "ambiguousPerformer:multiplePersonLikeBodies": "≥ 2 overlapping person-like bodies",
    "ambiguousPerformer:noPersonLikeBody": "≥ 2 plausible bodies, none person-like",
    "ambiguousPerformer:sequentialIdentities": "performer changes Kinect id (not stitched by adapter V1)",
    "insufficientObservedFrames": "selected performer observed in < 50 % of the frames",
    "noValidPreprocessingWindow:tooShort": "fewer than 15 real steps at stride 2 (< 29 frames): no window can pass Preprocessing V1",
    "noValidPreprocessingWindow:insufficientScaleSamples": "no deterministic window has ≥ 15 shoulder-scale samples (Preprocessing V1)",
}
STEM = re.compile(r"^S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})$")


def exclusion(r):
    if r["status"] == "noBody":
        return "emptyRecording"
    if r["status"] == "noPlausibleBody":
        return "noPlausiblePerformer"
    if r["status"] == "ambiguous":
        return f"ambiguousPerformer:{r['ambiguity']}"
    if r["flags"].count("0") > (1 - MIN_OBSERVED_FRACTION) * len(r["flags"]):
        return "insufficientObservedFrames"
    if wp.capacity(len(r["flags"])) < wp.MIN_VISIBLE:
        return "noValidPreprocessingWindow:tooShort"
    if not wp.usable_eval_plans(r["flags"]):
        return "noValidPreprocessingWindow:insufficientScaleSamples"
    return None


def dump(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
        fh.write("\n")


def build(rows, out):
    os.makedirs(out, exist_ok=True)
    label_of = {a: i for i, (a, _) in enumerate(ACTIONS)}
    split_of = {p: s for s, ps in SPLITS.items() for p in ps}
    included = defaultdict(list)
    excluded = []
    for r in sorted(rows, key=lambda r: r["name"]):
        reason = exclusion(r)
        if reason:
            excluded.append({"recording": r["name"], "action": f"A{r['A']:03d}", "split": split_of[r["P"]], "reason": reason})
        else:
            included[split_of[r["P"]]].append(r)
    for s in SPLITS:
        with open(os.path.join(out, f"{s}.txt"), "w") as fh:
            fh.write("".join(f"{r['name']}\n" for r in included[s]))

    dump(os.path.join(out, "actions.json"), {
        "classes": [{"index": i, "ntuAction": a, "ntuCode": f"A{a:03d}", "name": n} for i, (a, n) in enumerate(ACTIONS)],
        "ordering": "class index = rank of the NTU action id, ascending",
        "postponed": [{"ntuAction": a, "ntuCode": f"A{a:03d}", "name": n, "reason": why} for a, n, why in POSTPONED],
    })
    per_action_excl = defaultdict(Counter)
    for e in excluded:
        per_action_excl[e["action"]][e["reason"]] += 1
    dump(os.path.join(out, "excluded.json"), {
        "reasons": REASONS,
        "countsByReason": dict(sorted(Counter(e["reason"] for e in excluded).items())),
        "countsByAction": {a: dict(sorted(c.items())) for a, c in sorted(per_action_excl.items())},
        "excluded": excluded,
    })

    # statistics (+ expected training sampling behaviour, simulated with the frozen sampler)
    per_class = {}
    for i, (a, n) in enumerate(ACTIONS):
        entry = {"ntuCode": f"A{a:03d}", "name": n}
        for s in SPLITS:
            rs = [r for r in included[s] if r["A"] == a]
            entry[s] = {
                "recordings": len(rs),
                "shortRecordings": sum(len(r["flags"]) < wp.SPAN for r in rs),
                "evaluationWindows": sum(len(wp.usable_eval_plans(r["flags"])) for r in rs),
                "views": dict(sorted(Counter(VIEW[(r["C"], r["R"])] for r in rs).items())),
                "recordingsWithKinectJump": sum(r["centerJumps"] > 0 for r in rs),
            }
        per_class[str(i)] = entry
    train_recs = [dict(label=label_of[r["A"]], flags=r["flags"]) for r in included["train"]]
    sampler = wp.RecordingBalancedSampler(train_recs, random.Random(SAMPLER_SEED))
    hits, cls, vis = Counter(), Counter(), Counter()
    draws = 50 * len(train_recs)
    for _ in range(draws):
        i, plan = sampler.draw()
        hits[i] += 1
        cls[train_recs[i]["label"]] += 1
        vis[sum(k is not None for k in plan)] += 1
    w = sorted(hits[i] * len(train_recs) / draws for i in range(len(train_recs)))
    counts = [per_class[str(i)]["train"]["recordings"] for i in range(len(ACTIONS))]
    dump(os.path.join(out, "statistics.json"), {
        "recordings": {"considered": len(rows), "included": sum(len(v) for v in included.values()),
                       **{s: len(included[s]) for s in SPLITS}, "excluded": len(excluded)},
        "perClass": per_class,
        "trainClassBalance": {"min": min(counts), "max": max(counts), "maxOverMin": round(max(counts) / min(counts), 3)},
        "expectedTrainingSampling": {
            "simulatedDraws": draws, "seed": SAMPLER_SEED,
            "classSharePercent": {str(c): round(100 * cls[c] / draws, 2) for c in sorted(cls)},
            "relativeRecordingWeight": {"p5": round(w[len(w) // 20], 2), "p50": round(w[len(w) // 2], 2),
                                        "p95": round(w[19 * len(w) // 20], 2)},
            "visibleStepsPercent": {str(v): round(100 * vis[v] / draws, 2) for v in sorted(vis)},
        },
    })

    dump(os.path.join(out, "dataset-config.json"), {
        "name": "body-actions", "version": "1.0.0", "status": "frozen", "frozenOn": FROZEN_ON,
        "source": {"dataset": "NTU RGB+D 60", "modality": "3D skeletons (Kinect v2 .skeleton)", "recordingsTotal": 56880,
                   "file": "<ntuRoot>/<stem>.skeleton", "ntuRoot": "supplied by the consumer; never stored here"},
        "actions": {"ntuActionIds": [a for a, _ in ACTIONS], "classCount": len(ACTIONS), "mapping": "actions.json"},
        "subjects": {"protocol": "NTU RGB+D 60 cross-subject (Shahroudy et al., CVPR 2016); validation carved from the official training subjects",
                     "officialTrainSubjects": OFFICIAL_TRAIN, **SPLITS},
        "contracts": {"bodySchemaVersion": 1, "preprocessingVersion": 1,
                      "adapter": "ntu-adapter-v1 (research/body-actions/docs/ntu-adapter-v1.md): Tracked valid 1.0, Inferred valid 0.75, NotTracked/impossible invalid"},
        "temporal": {"sourceFps": 30, "modelFps": 15, "sourceStride": 2, "T": 30, "historySeconds": 2, "spanSourceFrames": wp.SPAN,
                     "frameFeatures": 64, "timestampMs": "frameIndex * 1000 / 30", "completeSequenceResampling": False,
                     "durationFeature": False, "policyImplementation": "research/body-actions/training/window_policy.py"},
        "evaluationWindows": {"rule": "windows end at source frames N-1, N-1-5, … while fully inside the recording; recordings shorter than 59 frames: one window ending at the last frame, earlier steps missing",
                              "hopSourceFrames": wp.EVAL_HOP, "deterministic": True, "recordingScore": "mean of window logits"},
        "trainingWindows": {"visibleSteps": f"Uniform{{{wp.MIN_VISIBLE}..{wp.T}}}, drawn independently of the class",
                            "shortRecordings": "if a recording cannot show V real steps, the draw is re-assigned to a uniformly chosen same-class recording that can",
                            "placement": "random stride phase, random crop of V consecutive steps, random offset inside the 30 steps; all other steps missing (mask 0)",
                            "fabrication": "never: plans select source frames or mark steps missing; no repetition, no interpolation beyond the source",
                            "usability": f"a draw must have ≥ {wp.MIN_SCALE_STEPS} shoulder-scale steps (Preprocessing V1); otherwise redrawn"},
        "sampling": {"unit": "recording (not window)", "procedure": "draw a recording uniformly, then one training window from it (above)",
                     "classWeighting": "none (train recordings per class: 493–529, max/min 1.073)"},
        "qualityPolicy": {"exclusions": "excluded.json (one machine-readable reason per recording)", "minObservedFraction": MIN_OBSERVED_FRACTION},
        "profileViewPolicy": "profile recordings (C002R001, C003R002) kept when a Preprocessing V1 window exists; view recorded in statistics.json",
        "kinectJumpPolicy": "kept unfiltered (> 0.5 m shoulderCenter steps); per-class counts in statistics.json",
        "preprocessingPolicy": "Preprocessing V1 unchanged: no torso-scale fallback, no camera-tilt correction",
        "generator": "research/body-actions/dataset/export-frame-flags.ts → research/body-actions/dataset/freeze_manifests.py",
    })
    with open(os.path.join(out, "README.md"), "w") as fh:
        fh.write("# Body Actions V1 (frozen)\n\n"
                 "NTU RGB+D 60, 17 body actions, subject-disjoint train / validation / test. Contract: `research/body-actions/docs/body-actions-v1.md`.\n"
                 "Recording stems only; the NTU files stay in the immutable local NTU folder (`<ntuRoot>/<stem>.skeleton`).\n"
                 "Regenerate: `node research/shared/run-ts.mjs research/body-actions/dataset/export-frame-flags.ts` then\n"
                 "`python3 research/body-actions/dataset/freeze_manifests.py` (byte-identical output).\n")
    return included, excluded


def verify(rows, out, included, excluded):
    label = {a: i for i, (a, _) in enumerate(ACTIONS)}
    lists = {s: open(os.path.join(out, f"{s}.txt")).read().split() for s in SPLITS}
    by_name = {r["name"]: r for r in rows}
    checks = {}
    checks["no duplicate within a split"] = all(len(v) == len(set(v)) for v in lists.values())
    checks["no recording in two splits"] = not (set(lists["train"]) & set(lists["validation"]) or set(lists["train"]) & set(lists["test"])
                                               or set(lists["validation"]) & set(lists["test"]))
    subj = {s: {int(STEM.match(n)[3]) for n in v} for s, v in lists.items()}
    checks["subjects of each manifest ⊆ its split"] = all(subj[s] <= set(SPLITS[s]) for s in SPLITS)
    tr, va, te = (set(SPLITS[s]) for s in ("train", "validation", "test"))
    checks["subject sets disjoint, cover 1..40"] = not (tr & va or tr & te or va & te) and tr | va | te == set(range(1, 41))
    checks["test subjects = official test subjects"] = te == set(range(1, 41)) - set(OFFICIAL_TRAIN)
    checks["all manifest files exist locally"] = all(os.path.isfile(os.path.join(NTU_DIR, f"{n}.skeleton")) for v in lists.values() for n in v)
    checks["every included recording is one of the 17 actions"] = all(by_name[n]["A"] in label for v in lists.values() for n in v)
    checks["every included recording has a selected performer"] = all(by_name[n]["status"] == "selected" for v in lists.values() for n in v)
    checks["every included recording has ≥ 1 usable deterministic window"] = all(wp.usable_eval_plans(by_name[n]["flags"]) for v in lists.values() for n in v)
    checks["Python usability == TS Preprocessing V1 on every eval window"] = all(
        [wp.is_usable(p, r["flags"]) for p in wp.eval_plans(len(r["flags"]))] == r["tsEval"] for r in rows if r["status"] == "selected")
    ex = json.load(open(os.path.join(out, "excluded.json")))
    checks["every exclusion has a known reason"] = all(e["reason"] in REASONS for e in ex["excluded"])
    checks["included + excluded = all recordings of the 17 actions, once"] = sorted(
        [n for v in lists.values() for n in v] + [e["recording"] for e in ex["excluded"]]) == sorted(by_name)
    acts = json.load(open(os.path.join(out, "actions.json")))["classes"]
    checks["class indices contiguous 0..16"] = [c["index"] for c in acts] == list(range(17))
    checks["mapping deterministic (ascending NTU id)"] = [c["ntuAction"] for c in acts] == sorted(c["ntuAction"] for c in acts)
    rng_a, rng_b = random.Random(7), random.Random(7)
    recs = [dict(label=label[by_name[n]["A"]], flags=by_name[n]["flags"]) for n in lists["train"]]
    sa, sb = wp.RecordingBalancedSampler(recs, rng_a), wp.RecordingBalancedSampler(recs, rng_b)
    checks["training draws reproducible under a fixed seed"] = [sa.draw() for _ in range(2000)] == [sb.draw() for _ in range(2000)]
    with tempfile.TemporaryDirectory() as tmp:
        build(rows, tmp)
        checks["manifests byte-identical when rebuilt"] = all(filecmp.cmp(os.path.join(out, f), os.path.join(tmp, f), shallow=False) for f in os.listdir(out))
    return checks


if __name__ == "__main__":
    rows = [json.loads(line) for line in gzip.open(FLAGS, "rt")]
    assert {r["A"] for r in rows} == {a for a, _ in ACTIONS} and len(rows) == 17 * 948, "unexpected input"
    included, excluded = build(rows, OUT)
    checks = verify(rows, OUT, included, excluded)
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    print(f"included: train {len(included['train'])}, validation {len(included['validation'])}, test {len(included['test'])}; "
          f"excluded {len(excluded)} {dict(Counter(e['reason'] for e in excluded))}")
    if not all(checks.values()):
        sys.exit(1)
