"""Body Actions V1 design — tables from recordings.jsonl.gz (analyze-candidates.ts). Read-only.

Usage: python3 research/body-actions/dataset/summarize_candidates.py [tmp/ntu_investigation/body_actions] [section…]
Sections: quality windows views scale glitch resample duration
"""
import gzip
import json
import sys
from collections import Counter, defaultdict

import numpy as np

DIR = sys.argv[1] if len(sys.argv) > 1 else "tmp/ntu_investigation/body_actions"
SECTIONS = set(sys.argv[2:]) or {"quality", "windows", "views", "scale", "glitch", "resample", "duration"}
ROWS = [json.loads(l) for l in gzip.open(f"{DIR}/recordings.jsonl.gz", "rt")]
NAMES = {5: "drop", 6: "pick up", 7: "throw", 8: "sit down", 9: "stand up", 10: "clapping", 22: "cheer up",
         23: "hand waving", 24: "kicking something", 26: "hopping", 27: "jump up", 31: "point to something",
         34: "rub two hands", 35: "nod head/bow", 36: "shake head", 38: "salute", 39: "put palms together",
         40: "cross hands in front", 42: "staggering", 43: "falling down"}
ACTIONS = sorted(NAMES)
by_action = defaultdict(list)
for r in ROWS:
    by_action[r["A"]].append(r)
sel = lambda rs: [r for r in rs if r["status"] == "selected"]  # noqa: E731
pct = lambda a, b: 100.0 * a / b if b else float("nan")  # noqa: E731
VIEW = {(1, 1): "45°", (1, 2): "45°", (2, 1): "profile", (3, 2): "profile", (2, 2): "front", (3, 1): "front"}
view = lambda r: VIEW[(r["C"], r["R"])]  # noqa: E731

if "quality" in SECTIONS:
    print("\n## A. quality per action (selected = one performer; V1 = whole selected sequence as one Preprocessing V1 window)")
    print("| A | action | raw | sel | empty | noPlaus | ambig | len min/p10/med/p90/max | missing % | valid % | inferred % of valid joints | frames w/ inferred % | V1 fail % | V1 fail % front/45°/profile | subj | cams | reps |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for a in ACTIONS:
        rs = by_action[a]
        s = sel(rs)
        st = Counter(r["status"] for r in rs)
        L = np.array([r["frames"] for r in s])
        miss = sum(r["missing"] for r in s) / sum(r["frames"] for r in s)
        valid = np.mean([r["validRate"] for r in s])
        inf = np.mean([r["inferredRate"] for r in s])
        fwi = np.mean([r["framesWithInferred"] for r in s])
        fail = [r for r in s if not r["v1Usable"]]
        fv = {v: pct(sum(1 for r in fail if view(r) == v), sum(1 for r in s if view(r) == v)) for v in ("front", "45°", "profile")}
        print(f"| A{a:03d} | {NAMES[a]} | {len(rs)} | {len(s)} | {st['noBody']} | {st['noPlausibleBody']} | {st['ambiguous']} | "
              f"{L.min()}/{int(np.percentile(L, 10))}/{int(np.median(L))}/{int(np.percentile(L, 90))}/{L.max()} | {100 * miss:.2f} | "
              f"{100 * valid:.3f} | {100 * inf:.1f} | {100 * fwi:.0f} | {pct(len(fail), len(s)):.1f} | "
              f"{fv['front']:.1f}/{fv['45°']:.1f}/{fv['profile']:.1f} | {len({r['P'] for r in s})} | {len({r['C'] for r in s})} | {len({r['R'] for r in s})} |")
    s_all = sel(ROWS)
    print(f"\nall candidates: raw {len(ROWS)}, selected {len(s_all)}, statuses {dict(Counter(r['status'] for r in ROWS))}, "
          f"ambiguities {dict(Counter(r['ambiguity'] for r in ROWS if r['ambiguity']))}")
    print("V1 failure reasons:", dict(Counter(r["v1Reason"] for r in s_all if not r["v1Usable"])))

if "views" in SECTIONS:
    s_all = sel(ROWS)
    print("\n## V1 whole-sequence failure by camera × replication (view) and by setup")
    for k in sorted({(r["C"], r["R"]) for r in s_all}):
        g = [r for r in s_all if (r["C"], r["R"]) == k]
        print(f"  C{k[0]}R{k[1]} ({VIEW[k]:7s}) n={len(g):5d} fail {pct(sum(not r['v1Usable'] for r in g), len(g)):5.1f}%  "
              f"median shoulder width {np.median([r['swMedian'] for r in g if r['swMedian']]):.3f}  frames in scale range {100 * np.mean([r['swInRangeFrac'] for r in g]):.1f}%")
    print("  by setup (fail %):", " ".join(f"S{s:02d}:{pct(sum(not r['v1Usable'] for r in s_all if r['S'] == s), sum(1 for r in s_all if r['S'] == s)):.1f}"
                                        for s in sorted({r['S'] for r in s_all})))
    prof = [r for r in s_all if view(r) == "profile"]
    print("  profile-view failures by subject (top):", Counter(r["P"] for r in prof if not r["v1Usable"]).most_common(8))

if "windows" in SECTIONS:
    s_all = sel(ROWS)
    print("\n## E/F. fixed windows: fits (≥ span, no padding), center crop/pad usable, sliding (hop 5) usable, coverage of the action")
    for key in ("W30s1", "W30s2", "W60s1", "W45s2"):
        fits = np.mean([r["windows"][key]["fits"] for r in s_all])
        cu = np.mean([r["windows"][key]["centerUsable"] for r in s_all])
        sl = sum(r["windows"][key]["slides"] for r in s_all)
        su = sum(r["windows"][key]["slidesUsable"] for r in s_all)
        cov = np.array([r["windows"][key]["coverage"] for r in s_all])
        print(f"  {key}: fits {100 * fits:.1f}% | center usable {100 * cu:.1f}% | sliding windows {sl} usable {pct(su, sl):.1f}% | "
              f"coverage of whole action p10/median {np.percentile(cov, 10):.2f}/{np.median(cov):.2f} | full coverage {100 * np.mean(cov >= 1):.1f}%")
    for T in (30, 60):
        print(f"  complete-sequence resampling to T={T}: usable {100 * np.mean([r['resampled'][f'R{T}'] for r in s_all]):.1f}% "
              f"(whole-sequence V1 usable {100 * np.mean([r['v1Usable'] for r in s_all]):.1f}%)")
    print("\n  per action: fits W60s1 / W30s2 %, full-coverage W30s2 %, W45s2 fits %")
    for a in ACTIONS:
        s = sel(by_action[a])
        f60 = np.mean([r["windows"]["W60s1"]["fits"] for r in s])
        f30 = np.mean([r["windows"]["W30s2"]["fits"] for r in s])
        c30 = np.mean([r["windows"]["W30s2"]["coverage"] >= 1 for r in s])
        f45 = np.mean([r["windows"]["W45s2"]["fits"] for r in s])
        print(f"    A{a:03d} {NAMES[a]:22s} {100 * f60:5.1f} / {100 * f30:5.1f}   {100 * c30:5.1f}   {100 * f45:5.1f}")

if "scale" in SECTIONS:
    s_all = sel(ROWS)
    print("\n## J/K. scale candidates (camera-space meters, per-recording medians)")
    for v in ("front", "45°", "profile"):
        g = [r for r in s_all if view(r) == v]
        sw = np.array([r["swMedian"] for r in g if r["swMedian"]])
        hw = np.array([r["hwMedian"] for r in g if r["hwMedian"]])
        to = np.array([r["torsoMedian"] for r in g if r["torsoMedian"]])
        print(f"  {v:7s} n={len(g)} shoulder p10/50/90 {np.percentile(sw, [10, 50, 90]).round(3)} | hip {np.percentile(hw, [10, 50, 90]).round(3)} | "
              f"torso {np.percentile(to, [10, 50, 90]).round(3)}")
    # same subject & setup: profile vs front ratio (view sensitivity)
    key = lambda r: (r["S"], r["P"])  # noqa: E731
    front = defaultdict(list)
    profile = defaultdict(list)
    for r in s_all:
        (front if view(r) == "front" else profile if view(r) == "profile" else {}).setdefault(key(r), []) if False else None
        if view(r) == "front":
            front[key(r)].append(r)
        elif view(r) == "profile":
            profile[key(r)].append(r)
    for meas in ("swMedian", "hwMedian", "torsoMedian"):
        ratios = [np.median([r[meas] for r in profile[k]]) / np.median([r[meas] for r in front[k]]) for k in front if k in profile]
        print(f"  view sensitivity {meas:12s}: same subject+setup, profile/front median ratio p10/50/90 {np.percentile(ratios, [10, 50, 90]).round(3)}")
    ok = [r for r in s_all if r["v1Usable"] and view(r) == "front"]
    for meas in ("hwMedian", "torsoMedian"):
        ratio = np.array([r[meas] / r["v1Scale"] for r in ok])
        print(f"  frontal, V1-usable: {meas}/V1 scale p1/p10/50/90/p99 {np.percentile(ratio, [1, 10, 50, 90, 99]).round(3)}  "
              f"CV {np.std(ratio) / np.mean(ratio):.3f}; corr with scale {np.corrcoef([r[meas] for r in ok], [r['v1Scale'] for r in ok])[0, 1]:.3f}")
    # within-recording stability (p90/p10 spread relative to median)
    for meas, lo, hi in (("shoulder", "swP10", "swMedian"), ("torso", "torsoP10", "torsoP90"), ("hip", "hwP10", "hwP90")):
        pass
    print("  within-recording torso spread (p90−p10)/median by action (crouch/fall sensitivity):")
    for a in ACTIONS:
        s = [r for r in sel(by_action[a]) if r["torsoMedian"]]
        spread = np.median([(r["torsoP90"] - r["torsoP10"]) / r["torsoMedian"] for r in s])
        hsp = np.median([(r["hwP90"] - r["hwP10"]) / r["hwMedian"] for r in s if r["hwMedian"]])
        print(f"    A{a:03d} {NAMES[a]:22s} torso {spread:.3f}  hip {hsp:.3f}")
    fails = [r for r in s_all if not r["v1Usable"]]
    print(f"  V1 failures n={len(fails)}: availability torso {100 * np.mean([r['torsoCount'] >= 0.5 * r['observed'] for r in fails]):.1f}% "
          f"| median torso {np.median([r['torsoMedian'] for r in fails if r['torsoMedian']]):.3f} vs usable {np.median([r['torsoMedian'] for r in s_all if r['v1Usable'] and r['torsoMedian']]):.3f}"
          f" | median shoulder width {np.median([r['swMedian'] for r in fails if r['swMedian']]):.3f} | hip {np.median([r['hwMedian'] for r in fails if r['hwMedian']]):.3f}"
          f" | frac frames in scale range p50/p90 {np.percentile([r['swInRangeFrac'] for r in fails], [50, 90]).round(3)}")
    print("  tolerant temporal sampling: failures with ≥25% / ≥10% scale-sample frames:",
          sum(r["swInRangeFrac"] >= 0.25 for r in fails), sum(r["swInRangeFrac"] >= 0.10 for r in fails), "of", len(fails))
    print("  V1 yaw by view (usable, |yaw| deg p10/50/90) and hip residual after yaw (|deg| p50/p90):")
    for v in ("front", "45°", "profile"):
        g = [r for r in s_all if view(r) == v and r["v1Usable"]]
        y = np.abs([r["v1YawDeg"] for r in g])
        hr = np.abs([r["hipResidualDeg"] for r in g if r["hipResidualDeg"] is not None])
        print(f"    {v:7s} yaw {np.percentile(y, [10, 50, 90]).round(1)}  hip residual {np.percentile(hr, [50, 90]).round(1)}  yawEstimated {100 * np.mean([r['v1YawEstimated'] for r in g]):.1f}%")

if "glitch" in SECTIONS:
    s_all = sel(ROWS)
    J = ["pelvis", "shoulderCenter", "head", "lShoulder", "lElbow", "lWrist", "rShoulder", "rElbow", "rWrist", "lHip", "lKnee", "lAnkle", "rHip", "rKnee", "rAnkle"]
    print("\n## N. glitch jumps (> 0.5 m between consecutive observed frames)")
    tot = sum(r["centerJumps"] for r in s_all)
    print(f"  shoulderCenter jumps {tot} in {sum(r['centerJumps'] > 0 for r in s_all)} recordings ({pct(sum(r['centerJumps'] > 0 for r in s_all), len(s_all)):.2f}%), "
          f"isolated spikes (return < 0.15 m within 3 frames) {sum(r['spikes'] for r in s_all)}")
    jj = np.sum([r["jumpsByJoint"] for r in s_all], axis=0)
    print("  jumps by joint:", {J[i]: int(v) for i, v in enumerate(jj)})
    print("  by action (recordings with a shoulderCenter jump %):", " ".join(f"A{a:03d}:{pct(sum(r['centerJumps'] > 0 for r in sel(by_action[a])), len(sel(by_action[a]))):.1f}" for a in ACTIONS))
    g = [r for r in s_all if r["normJumpStep"] is not None]
    print(f"  normalized tensors (whole-seq V1): max joint step at jump frames median {np.median([r['normJumpStep'] for r in g]):.2f} "
          f"vs p99 of ordinary frames {np.median([r['normStepP99'] for r in g]):.2f} (shoulder widths), n={len(g)}")

if "duration" in SECTIONS:
    s_all = sel(ROWS)
    print("\n## I. duration as a feature: nearest-median-duration classifier over the 20 actions (leave-subject-group-out not needed: no fit)")
    med = {a: np.median([r["frames"] for r in sel(by_action[a])]) for a in ACTIONS}
    acc = np.mean([min(ACTIONS, key=lambda a: abs(med[a] - r["frames"])) == r["A"] for r in s_all])
    print(f"  accuracy {100 * acc:.1f}% vs chance {100 / len(ACTIONS):.1f}%")
    for x, y in ((8, 9), (26, 27), (23, 38), (35, 36), (10, 34), (5, 6), (42, 43)):
        a, b = [np.array([r["frames"] for r in sel(by_action[k])]) for k in (x, y)]
        print(f"  A{x:03d} {NAMES[x]} median {np.median(a):.0f} vs A{y:03d} {NAMES[y]} median {np.median(b):.0f} frames")
