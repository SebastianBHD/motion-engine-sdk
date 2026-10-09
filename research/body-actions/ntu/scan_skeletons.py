"""Read-only structural validation + statistics over EVERY NTU `.skeleton` file.

Streams one file at a time per worker (bounded memory), never writes into the dataset.
Outputs (small) to --out:
  scan_summary.json   global aggregates (fixed-size histograms / counters)
  files.csv.gz        one row per file (status, counts)
  bodies.csv.gz       one row per (file, bodyID) track

Usage: python3 research/body-actions/ntu/scan_skeletons.py --data <nturgb+d_skeletons> --out tmp/ntu_investigation [--limit N]
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ntu_format import FILENAME_RE, KINECT_PARENTS, ParseError, parse_skeleton_text  # noqa: E402

J = 25
Z_BINS = np.linspace(0.0, 8.0, 161)
X_BINS = np.linspace(-4.0, 4.0, 161)
Y_BINS = np.linspace(-3.0, 3.0, 121)
BONE_BINS = np.linspace(0.0, 1.2, 241)
FRAME_BINS = np.arange(0, 701, 10)
SL, SR, HEAD, BASE, HIPL, HIPR = 4, 8, 3, 0, 12, 16

FILE_COLS = ["file", "S", "C", "P", "R", "A", "size", "md5", "status", "error_kind", "error_detail",
             "frames", "body_records", "zero_body_frames", "leading_zero_frames", "trailing_zero_frames",
             "max_bodies", "frames_1", "frames_2", "frames_3plus", "body_ids", "joint_count_other",
             "nonfinite", "zero_xyz", "nonpos_z", "tracked", "inferred", "not_tracked", "crlf_lines", "lines"]
BODY_COLS = ["file", "A", "body_id", "frames", "first", "last", "segments", "mean_base_z", "base_travel",
             "motion", "tracked_frac", "height", "width", "zero_xyz_frac"]


def analyze(path):
    name = os.path.basename(path)
    m = FILENAME_RE.match(name)
    row = dict.fromkeys(FILE_COLS, "")
    row.update(file=name, status="ok")
    if m:
        row.update(S=int(m[1]), C=int(m[2]), P=int(m[3]), R=int(m[4]), A=int(m[5]))
    agg = {}
    body_rows = []
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as e:
        row.update(status="unreadable", error_kind="unreadable", error_detail=str(e)[:80])
        return row, body_rows, agg
    row["size"] = len(data)
    row["md5"] = hashlib.md5(data).hexdigest()
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as e:
        row.update(status="invalid", error_kind="decode_error", error_detail=str(e)[:80])
        return row, body_rows, agg
    try:
        frames, bodies, joints, meta = parse_skeleton_text(text)
    except ParseError as e:
        row.update(status="invalid", error_kind=e.kind, error_detail=e.detail[:120])
        return row, body_rows, agg

    fr = np.array(frames, dtype=np.int64)
    nz = np.nonzero(fr)[0]
    row.update(frames=len(fr), body_records=len(bodies), crlf_lines=meta["crlf_lines"], lines=meta["lines"],
               zero_body_frames=int((fr == 0).sum()), max_bodies=int(fr.max()) if len(fr) else 0,
               frames_1=int((fr == 1).sum()), frames_2=int((fr == 2).sum()), frames_3plus=int((fr >= 3).sum()),
               leading_zero_frames=int(nz[0]) if len(nz) else len(fr),
               trailing_zero_frames=int(len(fr) - 1 - nz[-1]) if len(nz) else len(fr))
    jc = Counter(b[2] for b in bodies)
    row["joint_count_other"] = sum(v for k, v in jc.items() if k != J)
    agg["joint_counts"] = Counter({str(k): v for k, v in jc.items()})
    agg["frames_hist"] = np.histogram(np.clip(len(fr), 0, 699), FRAME_BINS)[0]
    agg["bodies_per_frame"] = Counter({str(k): int(v) for k, v in zip(*np.unique(fr, return_counts=True))})

    # body-line fields
    bc = Counter()
    lean = []
    for _, t, _ in bodies:
        bc[f"clippedEdges={t[1]}"] += 1
        bc[f"handLeftState={t[3]}"] += 1
        bc[f"handRightState={t[5]}"] += 1
        bc[f"handLeftConfidence={t[2]}"] += 1
        bc[f"handRightConfidence={t[4]}"] += 1
        bc[f"isRestricted={t[6]}"] += 1
        bc[f"bodyTrackingState={t[9]}"] += 1
        lean.append((float(t[7]), float(t[8])))
    agg["body_fields"] = bc
    lean = np.array(lean) if lean else np.zeros((0, 2))

    if row["joint_count_other"] or not bodies:
        row["body_ids"] = len({b[1][0] for b in bodies})
        return row, body_rows, agg

    B = joints.reshape(len(bodies), J, 12)
    xyz, ts = B[:, :, 0:3], B[:, :, 11]
    finite = np.isfinite(B).all(axis=2)
    zero = (xyz == 0).all(axis=2)
    row.update(nonfinite=int((~finite).sum()), zero_xyz=int(zero.sum()),
               nonpos_z=int((finite & ~zero & (xyz[:, :, 2] <= 0)).sum()),
               tracked=int((ts == 2).sum()), inferred=int((ts == 1).sum()), not_tracked=int((ts == 0).sum()))
    agg["ts_values"] = Counter({str(k): int(v) for k, v in zip(*np.unique(ts, return_counts=True))})
    agg["ts_per_joint"] = np.stack([(ts == s).sum(axis=0) for s in (0, 1, 2)], axis=1)  # [25,3]
    agg["zero_per_joint"] = zero.sum(axis=0)
    ok = finite & ~zero
    agg["z_hist"] = np.histogram(xyz[:, :, 2][ok], Z_BINS)[0]
    agg["x_hist"] = np.histogram(xyz[:, :, 0][ok], X_BINS)[0]
    agg["y_hist"] = np.histogram(xyz[:, :, 1][ok], Y_BINS)[0]
    for k, col in (("x", 0), ("y", 1), ("z", 2), ("depthX", 3), ("depthY", 4), ("colorX", 5), ("colorY", 6)):
        v = B[:, :, col][ok]
        if v.size:
            agg[f"range_{k}"] = [float(v.min()), float(v.max())]
    if lean.size:
        agg["range_leanX"] = [float(lean[:, 0].min()), float(lean[:, 0].max())]
        agg["range_leanY"] = [float(lean[:, 1].min()), float(lean[:, 1].max())]
    q = B[:, :, 7:11]
    qn = np.linalg.norm(q, axis=2)
    agg["zero_quat_per_joint"] = ((q == 0).all(axis=2) & ok).sum(axis=0)
    agg["quat_norm_hist"] = np.histogram(qn[ok & ~(q == 0).all(axis=2)], np.linspace(0, 2, 41))[0]

    # bone lengths (both endpoints Tracked), per Kinect bone
    tracked = (ts == 2) & ok
    bone = np.zeros((J, len(BONE_BINS) - 1), dtype=np.int64)
    for j, p in enumerate(KINECT_PARENTS):
        if p < 0:
            continue
        both = tracked[:, j] & tracked[:, p]
        if both.any():
            d = np.linalg.norm(xyz[both, j] - xyz[both, p], axis=1)
            bone[j] = np.histogram(np.clip(d, 0, 1.199), BONE_BINS)[0]
    agg["bone_hist"] = bone

    # mean joint offset from SpineBase (tracked), anatomy / axis checks
    rel_ok = tracked & tracked[:, [BASE]]
    rel = xyz - xyz[:, [BASE]]
    agg["rel_sum"] = np.where(rel_ok[:, :, None], rel, 0).sum(axis=0)
    agg["rel_n"] = rel_ok.sum(axis=0)
    both_sh = tracked[:, SL] & tracked[:, SR]
    dx = xyz[both_sh, SL, 0] - xyz[both_sh, SR, 0]
    dz = xyz[both_sh, SL, 2] - xyz[both_sh, SR, 2]
    cam = str(row["C"])
    agg["shoulder_dx"] = Counter({f"C{cam}:neg": int((dx < 0).sum()), f"C{cam}:pos": int((dx > 0).sum())})
    agg["shoulder_dz"] = Counter({f"C{cam}:neg": int((dz < 0).sum()), f"C{cam}:pos": int((dz > 0).sum())})
    up = tracked[:, HEAD] & tracked[:, BASE]
    agg["head_above_base"] = Counter({"yes": int((xyz[up, HEAD, 1] > xyz[up, BASE, 1]).sum()),
                                      "no": int((xyz[up, HEAD, 1] <= xyz[up, BASE, 1]).sum())})
    # colorX vs x relation (is the color image mirrored relative to camera X?)
    cx = B[:, :, 5][ok]
    if cx.size > 10 and np.std(xyz[:, :, 0][ok]) > 0:
        agg["corr_x_colorX"] = Counter({"pos" if np.corrcoef(xyz[:, :, 0][ok], cx)[0, 1] > 0 else "neg": 1})

    # per body-ID tracks
    ids = [b[1][0] for b in bodies]
    fidx = np.array([b[0] for b in bodies])
    row["body_ids"] = len(set(ids))
    for bid in dict.fromkeys(ids):
        sel = np.array([i for i, x in enumerate(ids) if x == bid])
        f_sel = fidx[sel]
        seg = 1 + int((np.diff(f_sel) > 1).sum())
        bxyz = xyz[sel]
        bok = ok[sel]
        base = bxyz[:, BASE]
        motion = float(np.abs(np.diff(bxyz, axis=0)).sum(axis=2).mean()) if len(sel) > 1 else 0.0
        valid_pts = bxyz[bok]
        h = float(np.ptp(bxyz[:, :, 1], axis=1).mean())
        w = float(np.ptp(bxyz[:, :, 0], axis=1).mean())
        body_rows.append({
            "file": name, "A": row["A"], "body_id": bid, "frames": len(sel), "first": int(f_sel[0]),
            "last": int(f_sel[-1]), "segments": seg, "mean_base_z": round(float(base[:, 2].mean()), 4),
            "base_travel": round(float(np.linalg.norm(base.max(0) - base.min(0))), 4),
            "motion": round(motion, 5), "tracked_frac": round(float((ts[sel] == 2).mean()), 4),
            "height": round(h, 4), "width": round(w, 4),
            "zero_xyz_frac": round(float(1 - bok.mean()) if valid_pts.size or True else 0, 4),
        })
    return row, body_rows, agg


def merge(total, part):
    for k, v in part.items():
        if isinstance(v, Counter):
            total.setdefault(k, Counter()).update(v)
        elif isinstance(v, np.ndarray):
            total[k] = total[k] + v if k in total else v.astype(np.float64 if v.dtype.kind == "f" else np.int64)
        elif k.startswith("range_"):
            if k in total:
                total[k] = [min(total[k][0], v[0]), max(total[k][1], v[1])]
            else:
                total[k] = list(v)


def to_json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Counter):
        return dict(sorted(o.items()))
    raise TypeError(type(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    names = sorted(os.listdir(args.data))
    paths = [os.path.join(args.data, n) for n in names if os.path.isfile(os.path.join(args.data, n))]
    if args.limit:
        paths = paths[:: max(1, len(paths) // args.limit)][: args.limit]
    os.makedirs(args.out, exist_ok=True)
    total, status, errors = {}, Counter(), Counter()
    t0 = time.time()
    with gzip.open(os.path.join(args.out, "files.csv.gz"), "wt", newline="") as ff, \
            gzip.open(os.path.join(args.out, "bodies.csv.gz"), "wt", newline="") as bf, \
            Pool(args.workers) as pool:
        fw = csv.DictWriter(ff, FILE_COLS)
        bw = csv.DictWriter(bf, BODY_COLS)
        fw.writeheader()
        bw.writeheader()
        for i, (row, body_rows, agg) in enumerate(pool.imap_unordered(analyze, paths, chunksize=8), 1):
            fw.writerow(row)
            bw.writerows(body_rows)
            merge(total, agg)
            status[row["status"]] += 1
            if row["error_kind"]:
                errors[row["error_kind"]] += 1
            if i % 5000 == 0:
                print(f"{i}/{len(paths)} files, {time.time() - t0:.0f}s", flush=True)
    elapsed = time.time() - t0
    summary = {"files_scanned": len(paths), "elapsed_s": round(elapsed, 1), "status": status,
               "error_kinds": errors, "bins": {"z": Z_BINS, "x": X_BINS, "y": Y_BINS, "bone": BONE_BINS,
                                               "frames": FRAME_BINS}, **total}
    with open(os.path.join(args.out, "scan_summary.json"), "w") as fh:
        json.dump(summary, fh, default=to_json)
    print(f"done: {len(paths)} files in {elapsed:.1f}s; status {dict(status)}; errors {dict(errors)}")


if __name__ == "__main__":
    main()
