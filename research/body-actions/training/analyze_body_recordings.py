"""Offline evaluation of labelled Body diagnostic recordings (browser inspector → Download). DIAGNOSTIC ONLY.

    python3 research/body-actions/training/analyze_body_recordings.py rec1.json rec2.json … [--all-windows] [--mask-probe]
                                                         [--no-verify] [--json summary.json]

1. Verifies reproduction: every recorded window is rebuilt from the recorded frames with the frozen Python
   preprocessing + encoder; its tensor hash must equal the browser's and its ONNX logits must match (CPU vs WASM,
   |Δ| ≤ 1e-4). A mismatch means live and offline semantics differ — fix that before trusting any statistic.
2. Per label: unique windows, window status, RAW top-1 distribution, mean/median class probabilities, max softmax
   probability (MSP), top1−top2 margin, normalized entropy, accepted-action distribution, motion diagnostics.
3. Open-set view: distributions of every candidate signal for idle/OOD vs known-action recordings (AUROC as a
   separation summary) and a focused look at windows whose raw top-1 is "staggering".

Raw probabilities are uncalibrated scores of a 17-way closed-set classifier with no idle class: "staggering 0.9" is
NOT a 90 % chance of staggering. Nothing here changes the model, thresholds or runtime policy.

--all-windows   evaluate EVERY unique 15 Hz window of each recording offline (causal rule), not only those the
                live cadence inferred (k > 1 records a subset) — INCLUDING windows the live readiness gate
                blocked, so blocked partial-body input can be compared with what the model would have said.
--mask-probe    counterfactual: re-run each window with all lower-body joints masked (as if legs were not tracked)
                and report the change in raw output. Probing only — never a production rule.
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import body_recording as br  # noqa: E402

GROUP_ORDER = ["negative", "known", "ood", "custom"]
MOTION_KEYS = ["jointSpeed", "upperBodySpeed", "lowerBodySpeed", "rootSpeed", "rootDisplacement", "poseStd",
               "jointCompleteness", "lowerBodyCompleteness", "rootCompleteness", "maskFlips", "lowerBodyMaskFlips"]
SIGNALS = ["msp", "margin", "entropy"] + MOTION_KEYS
LOGIT_TOL = 1e-4
MOTION_TOL = 1e-9


def recorded_files(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(p.glob("*.json")) if p.is_dir() else [p]
    return out


def scores(probs):
    s = np.sort(probs)[::-1]
    entropy = float(-(probs * np.log(np.clip(probs, 1e-300, 1))).sum() / math.log(len(probs)))
    return {"msp": float(s[0]), "margin": float(s[0] - s[1]), "entropy": entropy}


def collect(rec, name, model, verify=True, all_windows=False, mask_probe=False):
    labels = model.labels
    sessions = {s["sessionId"]: (s, br.expand_frames(s)) for s in rec["sessions"]}
    check = Counter()
    worst = {"logits": 0.0, "motion": 0.0}
    problems = []
    recorded = {(w["id"]["sessionId"], w["id"]["endGridIndex"]): w for w in rec["windows"]}
    if verify:
        pending = []
        for w in rec["windows"]:
            if w["tensorHash"] is None:
                continue
            sid, end = w["id"]["sessionId"], w["id"]["endGridIndex"]
            if sid not in sessions:
                check["notReproducible"] += 1
                continue
            s, frames = sessions[sid]
            win, _ = br.build_causal_window(frames, s["anchorMs"], end, w["cutoffMs"])
            feats = br.encode(win)
            check["hashChecked"] += 1
            if br.fnv1a_float32(feats) != w["tensorHash"]:
                check["hashMismatch"] += 1
                problems.append(f"{name}: window {sid}:{end} tensor hash differs (live {w['tensorHash']} vs offline {br.fnv1a_float32(feats)})")
            if w.get("motion"):
                m = br.body_motion(win["positions"], win["mask"], win["root"], win["rootMask"])
                for k in MOTION_KEYS:
                    a, b = m[k], w["motion"][k]
                    d = 0.0 if a is None and b is None else (math.inf if (a is None) != (b is None) else abs(a - b))
                    worst["motion"] = max(worst["motion"], d)
            if w["status"] == "inferred":
                pending.append((w, feats))
        if pending:
            logits = model.logits(np.stack([f for _, f in pending]))
            for (w, _), lg in zip(pending, logits):
                check["logitsChecked"] += 1
                worst["logits"] = max(worst["logits"], float(np.abs(lg - np.asarray(w["logits"])).max()))
        if worst["logits"] > LOGIT_TOL:
            problems.append(f"{name}: logits differ from the browser by {worst['logits']:.2e} (> {LOGIT_TOL})")
        if worst["motion"] > MOTION_TOL:
            problems.append(f"{name}: motion diagnostics differ by {worst['motion']:.2e}")

    rows = []
    base = {"file": name, "label": rec["label"], "group": rec["labelGroup"], "expected": rec.get("expectedModelLabel")}
    if all_windows:
        todo = []
        for sid, (s, frames) in sessions.items():
            for end in br.all_window_ends(s):
                win, _ = br.build_causal_window(frames, s["anchorMs"], end)
                status = br.window_status(win)
                rw = recorded.get((sid, end))
                row = {**base, "session": sid, "end": end, "status": status, "probs": None, "clean": br.full_body_clean(win),
                       "gate": (rw or {}).get("gate"), "accepted": (rw or {}).get("accepted"), "live": rw is not None,
                       "motion": br.body_motion(win["positions"], win["mask"], win["root"], win["rootMask"]) if win and win["normalization"]["usable"] else None}
                rows.append(row)
                if status == "ok":
                    todo.append((row, win))
        if todo:
            logits = model.logits(np.stack([br.encode(w) for _, w in todo]))
            for (row, win), lg in zip(todo, logits):
                row["probs"] = br.softmax(lg)
                row["status"] = "inferred"
                row["_win"] = win
    else:
        for w in rec["windows"]:
            gate = w.get("gate")
            rows.append({**base, "session": w["id"]["sessionId"], "end": w["id"]["endGridIndex"], "status": w["status"],
                         "gate": gate, "clean": gate.get("windowClean") if gate else None,
                         "probs": np.asarray(w["probabilities"]) if w["status"] == "inferred" else None,
                         "accepted": w.get("accepted"), "live": True, "motion": w.get("motion")})
    for r in rows:
        if r["probs"] is not None:
            r.update(scores(r["probs"]))
            r["top1"] = labels[int(np.argmax(r["probs"]))]
    if mask_probe:
        probe = []
        for r in rows:
            if r["probs"] is None:
                continue
            win = r.get("_win")
            if win is None:
                s, frames = sessions[r["session"]]
                win, _ = br.build_causal_window(frames, s["anchorMs"], r["end"], recorded[(r["session"], r["end"])]["cutoffMs"])
            w = {k: np.array(win[k], copy=True) for k in ("positions", "mask", "root", "rootMask")}
            w["positions"][:, br.LOWER, :] = 0
            w["mask"][:, br.LOWER] = 0
            probe.append((r, br.encode(w)))
        if probe:
            for (r, _), lg in zip(probe, model.logits(np.stack([f for _, f in probe]))):
                r["probeProbs"] = br.softmax(lg)
    for r in rows:
        r.pop("_win", None)
    return rows, dict(check), worst, problems


def q(values, p):
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.percentile(v, p)) if v else None


def fmt(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def dist(values):
    v = [x for x in values if x is not None]
    if not v:
        return "n/a"
    return f"mean {np.mean(v):.3f} · median {np.median(v):.3f} · p10 {np.percentile(v, 10):.3f} · p90 {np.percentile(v, 90):.3f}"


def auroc(pos, neg):
    """P(signal(known) > signal(idle/OOD)) with ties = 0.5 (Mann–Whitney). 0.5 = no separation."""
    pos, neg = [x for x in pos if x is not None], [x for x in neg if x is not None]
    if not pos or not neg:
        return None
    allv = np.array(pos + neg)
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def signal(r, key):
    return r.get(key) if key in ("msp", "margin", "entropy") else (r["motion"] or {}).get(key)


def report(rows, labels, out=print):
    by_label = defaultdict(list)
    for r in rows:
        by_label[(GROUP_ORDER.index(r["group"]) if r["group"] in GROUP_ORDER else 9, r["label"])].append(r)
    summary = {}
    for (_, label), rs in sorted(by_label.items()):
        inferred = [r for r in rs if r["probs"] is not None]
        status = Counter(r["status"] for r in rs)
        files = sorted({r["file"] for r in rs})
        out(f"\n{label}  [{rs[0]['group']}]  ({len(files)} recording(s))")
        out("-" * 72)
        out(f"unique windows {len(rs)} · inferred {len(inferred)} · status " + ", ".join(f"{k} {v}" for k, v in status.most_common()))
        s = {"windows": len(rs), "inferred": len(inferred), "status": dict(status), "files": files}
        gated = [r for r in rs if r.get("gate")]
        if gated:
            allowed = sum(1 for r in gated if r["gate"]["allowed"])
            blocked = Counter(r["gate"]["blockedReason"] or "not submitted (other)" for r in gated if not r["gate"]["allowed"])
            ready = Counter(r["gate"]["readiness"] for r in gated)
            modes = Counter(br.tracking_mode(r["gate"]) for r in gated)
            missing = Counter(j for r in gated if not r["gate"]["allowed"] for j in r["gate"]["missingJoints"])
            out(f"gate (live): submitted {100 * allowed / len(gated):.0f}% · blocked " + (", ".join(f"{k} {v}" for k, v in blocked.most_common()) or "none")
                + " · readiness at cutoff " + ", ".join(f"{k} {v}" for k, v in ready.most_common()) + " · mode " + ", ".join(f"{k} {v}" for k, v in modes.most_common()))
            if missing:
                out("  most often missing while blocked: " + ", ".join(f"{k} {v}" for k, v in missing.most_common(6)))
            s.update(gate={"submitted": allowed / len(gated), "blocked": dict(blocked), "readiness": dict(ready)})
        if inferred:
            P = np.stack([r["probs"] for r in inferred])
            top = Counter(r["top1"] for r in inferred)
            out("RAW top-1 distribution:")
            for cls, n in top.most_common():
                out(f"  {cls:<22} {100 * n / len(inferred):5.1f}%  ({n})")
            mean, med = P.mean(0), np.median(P, 0)
            out("class probability (mean / median), classes with mean ≥ 1%:")
            for i in np.argsort(-mean):
                if mean[i] >= 0.01:
                    out(f"  {labels[i]:<22} {mean[i]:.3f} / {med[i]:.3f}")
            st = labels.index("staggering")
            out(f"mean staggering probability: {mean[st]:.3f} · median: {med[st]:.3f}")
            clean = [r for r in inferred if r.get("clean")]
            if clean and len(clean) < len(inferred):
                C = np.stack([r["probs"] for r in clean])
                ctop = Counter(r["top1"] for r in clean)
                out(f"clean full-body windows only (what the gate allows): n={len(clean)} · staggering mean {C.mean(0)[st]:.3f} · top-1 "
                    + ", ".join(f"{k} {100 * v / len(clean):.0f}%" for k, v in ctop.most_common(3)))
            for key, title in [("msp", "max softmax prob"), ("margin", "top1−top2 margin"), ("entropy", "entropy (normalized)")]:
                out(f"{title:<22} {dist([r[key] for r in inferred])}")
            acc = Counter((r["accepted"] or {}).get("label", "none") if r["live"] else "not inferred live" for r in inferred)
            out("accepted action (runtime policy, NOT model quality): " + ", ".join(f"{k} {100 * v / len(inferred):.0f}%" for k, v in acc.most_common()))
            exp = inferred[0]["expected"]
            if exp:
                out(f"expected '{exp}': raw top-1 hit rate {100 * top.get(exp, 0) / len(inferred):.1f}% · mean p {mean[labels.index(exp)]:.3f}")
            if "probeProbs" in inferred[0]:
                PP = np.stack([r["probeProbs"] for r in inferred])
                ptop = Counter(labels[int(i)] for i in PP.argmax(1))
                out(f"[mask probe: legs masked] staggering mean {PP.mean(0)[st]:.3f} (was {mean[st]:.3f}) · top-1 " +
                    ", ".join(f"{k} {100 * v / len(inferred):.0f}%" for k, v in ptop.most_common(4)))
            s.update(top1={k: v / len(inferred) for k, v in top.items()}, meanProbs=dict(zip(labels, mean.round(5).tolist())),
                     medianProbs=dict(zip(labels, med.round(5).tolist())), accepted=dict(acc))
        motion = [r for r in rs if r["motion"]]
        if motion:
            out("motion (diagnostic, shoulder widths; speeds per second):")
            for k in MOTION_KEYS:
                out(f"  {k:<22} {dist([r['motion'][k] for r in motion])}")
        summary[label] = s

    known = [r for r in rows if r["group"] == "known" and r["probs"] is not None]
    other = [r for r in rows if r["group"] in ("negative", "ood") and r["probs"] is not None]
    out("\nOPEN-SET VIEW · idle/OOD vs known-action windows (distributions only; no rule is derived here)")
    out("=" * 72)
    out(f"known-action windows {len(known)} · idle/OOD windows {len(other)}")
    sep = {}
    for key in SIGNALS:
        a = auroc([signal(r, key) for r in known], [signal(r, key) for r in other])
        sep[key] = a
        out(f"  {key:<22} known: median {fmt(q([signal(r, key) for r in known], 50))} · idle/OOD: median {fmt(q([signal(r, key) for r in other], 50))}"
            f" · AUROC {fmt(a, 2)}")
    out("  (AUROC 0.5 = no separation; > 0.5 = larger in known actions; < 0.5 = larger in idle/OOD)")
    stag = [r for r in rows if r.get("top1") == "staggering"]
    if stag:
        out("\nwindows whose RAW top-1 is 'staggering', by recording label:")
        for label in sorted({r["label"] for r in stag}):
            rs = [r for r in stag if r["label"] == label]
            out(f"  {label:<22} n={len(rs):<4} stagger p median {fmt(q([r['msp'] for r in rs], 50))} · joint speed median "
                f"{fmt(q([signal(r, 'jointSpeed') for r in rs], 50))} · lower-body speed {fmt(q([signal(r, 'lowerBodySpeed') for r in rs], 50))}"
                f" · root speed {fmt(q([signal(r, 'rootSpeed') for r in rs], 50))} · leg completeness {fmt(q([signal(r, 'lowerBodyCompleteness') for r in rs], 50), 2)}"
                f" · leg mask flips {fmt(q([signal(r, 'lowerBodyMaskFlips') for r in rs], 50), 0)}")
    return {"labels": summary, "separationAUROC": sep}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--all-windows", action="store_true")
    ap.add_argument("--mask-probe", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    model = br.Model()
    rows, problems, checks = [], [], {}
    for path in recorded_files(args.paths):
        rec = br.load_recording(path)
        r, check, worst, probs = collect(rec, path.name, model, verify=not args.no_verify, all_windows=args.all_windows, mask_probe=args.mask_probe)
        rows += r
        problems += probs
        checks[path.name] = {**check, "maxLogitAbsDiff": worst["logits"], "maxMotionAbsDiff": worst["motion"]}
        print(f"{path.name}: label {rec['label']} · {sum(len(s['frames']) for s in rec['sessions'])} frames · "
              f"{len(rec['windows'])} recorded windows · cadence 1/{rec['runtime']['windowStep']} · reproduction {check or 'skipped'}")
    if problems:
        print("\nREPRODUCTION PROBLEMS (live ≠ offline):")
        for p in problems:
            print("  " + p)
    print("\nRAW model output is evaluated; probabilities are uncalibrated closed-set scores (no idle class).")
    summary = report(rows, model.labels)
    if args.json:
        Path(args.json).write_text(json.dumps({"reproduction": checks, "problems": problems, **summary}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
