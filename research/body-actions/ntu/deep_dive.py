"""Read-only follow-up analyses on NTU skeletons (after scan_skeletons.py).

Streams files one at a time per worker; prints results and writes <out>/deep_dive.json.
  handedness   which labelled hand moves more in one-hand actions (anatomical vs mirrored labels)
  view         body yaw (shoulder line in camera XZ) per camera × replication
  tilt         spine angle vs camera +Y per setup (camera pitch / subject lean)
  inferred     bone-length consistency when an endpoint is Inferred vs Tracked
  zero_bodies  what body records containing xyz = (0,0,0) joints look like
  lengths      frame-count distribution per action and vs window lengths
  multibody    body-ID tracks in single-person vs two-person actions

Usage: python3 research/body-actions/ntu/deep_dive.py --data <nturgb+d_skeletons> --scan tmp/ntu_investigation
"""
import argparse
import csv
import gzip
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ntu_format import FILENAME_RE, parse_skeleton_text  # noqa: E402

BASE, SMID, SSH, SL, SR, WL, WR, HL, HR, EL, ER, AL, AR = 0, 1, 20, 4, 8, 6, 10, 7, 11, 5, 9, 14, 18
ONE_HAND_ACTIONS = {23: "hand waving", 31: "point to something", 38: "salute"}   # names: NTU paper, not in files
KICK_ACTIONS = {24: "kicking something"}
FOREARM = [(EL, WL), (ER, WR)]
YAW_BINS = np.arange(-180, 181, 10)
TILT_BINS = np.arange(-60, 61, 2)


def main_body(bodies, joints):
    """Longest-present body ID (investigation heuristic only)."""
    ids = Counter(b[1][0] for b in bodies)
    bid = ids.most_common(1)[0][0]
    sel = np.array([i for i, b in enumerate(bodies) if b[1][0] == bid])
    return joints.reshape(len(bodies), 25, 12)[sel]


def analyze(path):
    m = FILENAME_RE.match(os.path.basename(path))
    S, C, P, R, A = (int(g) for g in m.groups())
    frames, bodies, joints, _ = parse_skeleton_text(open(path).read())
    out = {"S": S, "C": C, "R": R, "A": A}
    if not bodies:
        return out
    B = joints.reshape(len(bodies), 25, 12)
    xyz, ts = B[:, :, :3], B[:, :, 11]
    zero = (xyz == 0).all(axis=2)

    # zero-xyz body records
    zb = zero.any(axis=1)
    if zb.any():
        out["zero_records"] = [{"zero_joints": int(zero[i].sum()), "body_ts": bodies[i][1][9],
                                "zero_joint_ts": sorted(set(ts[i][zero[i]].astype(int).tolist()))}
                               for i in np.nonzero(zb)[0]]

    M = main_body(bodies, joints)
    mx, mts = M[:, :, :3], M[:, :, 11]
    ok = ~(mx == 0).all(axis=2)
    # handedness: mean per-frame speed of each labelled hand (whole track)
    if A in ONE_HAND_ACTIONS or A in KICK_ACTIONS and len(M) > 2:
        a, b = (HL, HR) if A in ONE_HAND_ACTIONS else (AL, AR)
        sp = np.linalg.norm(np.diff(mx[:, [a, b]], axis=0), axis=2).mean(axis=0)
        out["hand_speed"] = [float(sp[0]), float(sp[1])]
    # yaw: shoulder line L→R in camera XZ. atan2(dz, dx) of (R − L); 0° = R at +X (facing camera)
    both = ok[:, SL] & ok[:, SR]
    if both.any():
        d = (mx[both, SR] - mx[both, SL]).mean(axis=0)
        out["yaw"] = float(np.degrees(np.arctan2(-d[2], d[0])))
    # tilt: spine SpineBase→SpineShoulder angle from +Y in the camera YZ plane (+ = top toward camera)
    sp_ok = ok[:, BASE] & ok[:, SSH] & (mts[:, BASE] == 2) & (mts[:, SSH] == 2)
    if sp_ok.any():
        v = (mx[sp_ok, SSH] - mx[sp_ok, BASE]).mean(axis=0)
        out["tilt"] = float(np.degrees(np.arctan2(-v[2], v[1])))
        out["base_y"] = float(mx[sp_ok, BASE, 1].mean())
        out["base_z"] = float(mx[sp_ok, BASE, 2].mean())
    # inferred-endpoint forearm lengths vs per-track tracked median
    fl = {"tt": [], "inf": []}
    for e, w in FOREARM:
        L = np.linalg.norm(mx[:, w] - mx[:, e], axis=1)
        tt = (mts[:, e] == 2) & (mts[:, w] == 2) & ok[:, e] & ok[:, w]
        inf = ((mts[:, e] == 1) | (mts[:, w] == 1)) & ok[:, e] & ok[:, w]
        if tt.sum() >= 5:
            ref = np.median(L[tt])
            fl["tt"] += np.abs(L[tt] - ref).tolist()
            fl["inf"] += np.abs(L[inf] - ref).tolist()
    out["forearm_dev"] = {k: np.histogram(np.clip(v, 0, 0.499), np.linspace(0, 0.5, 51))[0].tolist() for k, v in fl.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scan", required=True)
    args = ap.parse_args()
    paths = [os.path.join(args.data, n) for n in sorted(os.listdir(args.data))]
    res = {}

    hand = defaultdict(lambda: Counter())
    yaw = defaultdict(lambda: np.zeros(len(YAW_BINS) - 1, int))
    tilt = defaultdict(list)
    base = defaultdict(list)
    fdev = {"tt": np.zeros(50, int), "inf": np.zeros(50, int)}
    zrec = Counter()
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for o in pool.imap_unordered(analyze, paths, chunksize=8):
            if "hand_speed" in o:
                l, r = o["hand_speed"]
                hand[o["A"]]["left_labelled_faster" if l > r else "right_labelled_faster"] += 1
            if "yaw" in o:
                yaw[f"C{o['C']}R{o['R']}"] += np.histogram([o["yaw"]], YAW_BINS)[0]
            if "tilt" in o:
                tilt[f"S{o['S']:03d}C{o['C']}"].append(o["tilt"])
                base[f"S{o['S']:03d}C{o['C']}"].append((o["base_y"], o["base_z"]))
            if "forearm_dev" in o:
                for k in fdev:
                    fdev[k] += np.array(o["forearm_dev"][k])
            for z in o.get("zero_records", []):
                zrec[f"zero_joints={z['zero_joints']} body_ts={z['body_ts']} joint_ts={z['zero_joint_ts']}"] += 1

    res["handedness"] = {f"A{a:03d} {({**ONE_HAND_ACTIONS, **KICK_ACTIONS})[a]}": dict(c) for a, c in sorted(hand.items())}
    res["yaw_mode_deg"] = {k: {"mode_bin": int(YAW_BINS[np.argmax(v)]), "median_bin": int(YAW_BINS[np.searchsorted(np.cumsum(v), v.sum() / 2)]),
                               "hist_nonzero": {int(YAW_BINS[i]): int(c) for i, c in enumerate(v) if c > v.sum() * 0.02}}
                           for k, v in sorted(yaw.items())}
    res["tilt_deg_by_setup_camera"] = {k: [round(float(np.median(v)), 1), round(float(np.percentile(v, 10)), 1),
                                           round(float(np.percentile(v, 90)), 1)] for k, v in sorted(tilt.items())}
    res["spine_base_y_z_median"] = {k: np.round(np.median(np.array(v), axis=0), 2).tolist() for k, v in sorted(base.items())}

    def q(h, qs=(0.5, 0.9, 0.99)):
        c = np.cumsum(h) / max(1, h.sum())
        return [round(0.01 * (np.searchsorted(c, x) + 1), 2) for x in qs]
    res["forearm_abs_dev_m_p50_p90_p99"] = {"both_tracked": q(fdev["tt"]), "an_endpoint_inferred": q(fdev["inf"]),
                                             "n": {k: int(v.sum()) for k, v in fdev.items()}}
    res["zero_xyz_body_records"] = dict(zrec.most_common(12))

    # lengths + multibody from the scan CSVs
    files = list(csv.DictReader(gzip.open(os.path.join(args.scan, "files.csv.gz"), "rt")))
    fr = defaultdict(list)
    for r in files:
        if r["body_records"] != "0":
            fr[int(r["A"])].append(int(r["frames"]))
    allf = np.array([x for v in fr.values() for x in v])
    res["frames_overall"] = {"p1_p5_p50_p95_p99": np.percentile(allf, [1, 5, 50, 95, 99]).tolist(),
                             **{f"frac_lt_{t}": round(float((allf < t).mean()), 4) for t in (30, 45, 60, 90)}}
    med = {a: float(np.median(v)) for a, v in fr.items()}
    res["frames_median_per_action"] = {f"A{a:03d}": med[a] for a in sorted(med)}
    res["frames_shortest_actions"] = sorted(med.items(), key=lambda kv: kv[1])[:5]
    res["frames_longest_actions"] = sorted(med.items(), key=lambda kv: -kv[1])[:5]

    bodies = list(csv.DictReader(gzip.open(os.path.join(args.scan, "bodies.csv.gz"), "rt")))
    by_file = defaultdict(list)
    for b in bodies:
        by_file[b["file"]].append(b)
    mb = {"single_person_A001_049": Counter(), "two_person_A050_060": Counter()}
    extra = []
    for f, bs in by_file.items():
        a = int(bs[0]["A"])
        g = "single_person_A001_049" if a < 50 else "two_person_A050_060"
        mb[g][f"body_ids={len(bs)}"] += 1
        if a < 50 and len(bs) > 1:
            bs = sorted(bs, key=lambda b: -int(b["frames"]))
            main_frames = int(bs[0]["frames"])
            for b in bs[1:]:
                extra.append((int(b["frames"]) / main_frames, float(b["motion"]), float(b["height"]), float(b["tracked_frac"])))
        mb[g]["segments>1 (a body ID disappears and returns)"] += any(int(b["segments"]) > 1 for b in bs)
    res["multibody"] = {k: dict(v) for k, v in mb.items()}
    if extra:
        e = np.array(extra)
        res["single_person_secondary_bodies"] = {
            "n": len(e),
            "frames_ratio_to_main_p10_p50_p90": np.round(np.percentile(e[:, 0], [10, 50, 90]), 3).tolist(),
            "frac_with_frames_ratio_ge_0.9": round(float((e[:, 0] >= 0.9).mean()), 3),
            "height_m_p10_p50_p90": np.round(np.percentile(e[:, 2], [10, 50, 90]), 3).tolist(),
            "tracked_frac_p10_p50_p90": np.round(np.percentile(e[:, 3], [10, 50, 90]), 3).tolist(),
        }
    main_h = [float(b["height"]) for f, bs in by_file.items() if int(bs[0]["A"]) < 50
              for b in [max(bs, key=lambda b: int(b["frames"]))]]
    res["single_person_main_body_height_m_p10_p50_p90"] = np.round(np.percentile(main_h, [10, 50, 90]), 3).tolist()

    with open(os.path.join(args.scan, "deep_dive.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
