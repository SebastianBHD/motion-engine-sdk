"""Streaming, deterministic audit of the raw HaGRIDv2 annotations (no images, no training, no dataset export).

    python3 research/hand-gestures/training/audit_hagrid.py                                    # annotations/ → research/hand-gestures/docs/hagrid-v2-audit.json
    python3 research/hand-gestures/training/audit_hagrid.py --only no_gesture --split val --out /tmp/a.json --no-hash

`annotations/` is read-only input; --out may not point inside it.

RESOURCE CONTRACT (v1 of this auditor exhausted a 16 GB machine: an n × n pairwise landmark-distance tensor per
"user" — all records without user_id shared one — with two runs in parallel):
  - one process, files strictly sequential, records streamed one at a time (hagrid_annotations.iter_records);
  - a second concurrent run is refused (advisory lock in the temp dir, released automatically on exit);
  - no landmark array outlives the record that produced it — near-duplicate detection hashes grid-quantized
    landmarks into per-file counters, there is NO pairwise (n × n) computation anywhere;
  - every scalar distribution is a fixed-bin histogram (O(bins)), never a list of values;
  - state that does grow: per-user counters/sets (O(users)), one 8-byte digest per record for duplicate image
    ids (O(records), ≈1.1M → < 150 MB), per-file digest counters (O(hands in the current file));
  - peak RSS is checked periodically; past --max-rss-mb (default 2048) the run aborts without writing output.
    The check is periodic, so it cannot stop a single huge allocation — bounded algorithms are the real guarantee.

Output: one JSON document of statistics (sorted keys, rounded floats, no timestamps) — identical for identical input.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hagrid_annotations as ha  # noqa: E402

AUDIT_VERSION = 2
UUID4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
COORD_BINS = np.round(np.arange(-0.5, 1.5001, 0.01), 4)
PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)
# Gesture-labelled open, upright hands used to expose the mixture of image aspects (see upright_palm_log_ratio).
ASPECT_PROBE_SOURCES = ("palm", "stop", "peace", "three", "four")
ASPECT_MODE_SPLIT = 0.35  # log-ratio between the two observed modes (≈0.05 and ≈0.6)
# Near-duplicate probe: hands of the same (user, source file) whose landmarks fall in the same cell of this grid
# (normalized image units, absolute positions ⇒ same framing ⇒ burst-like). A lower bound: near-identical hands
# straddling a cell boundary are missed. Linear time, memory O(hands in one file).
NEAR_DUPLICATE_GRID = 0.01

DEFAULT_MAX_RSS_MB = 2048
RSS_CHECK_EVERY = 1000  # records
PROGRESS_EVERY = 10000  # records
LOCK_NAME = "hagrid_audit.lock"


def r6(x):
    return float(round(float(x), 6))


def counter(c):
    return {str(k): int(v) for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))}


def count_pct(values: Counter):
    """Exact nearest-rank percentiles of an integer multiset given as {value: multiplicity}."""
    n = sum(values.values())
    if n == 0:
        return None
    items = sorted(values.items())
    out = {"n": int(n), "mean": r6(sum(v * c for v, c in items) / n)}
    for p in PERCENTILES:
        rank = round(p / 100 * (n - 1))
        acc = 0
        for v, c in items:
            acc += c
            if acc > rank:
                out[f"p{p}"] = r6(v)
                break
    return out


class Hist:
    """Fixed-bin histogram on [lo, hi) + under/overflow, with exact n / mean / min / max. O(bins) memory.

    Percentiles are approximate (the upper edge of the bin holding the rank; error ≤ one bin width) and None
    when the rank falls in the under/overflow bin.
    """

    __slots__ = ("lo", "hi", "bins", "counts", "n", "total", "min", "max")

    def __init__(self, lo: float, hi: float, bins: int):
        self.lo, self.hi, self.bins = lo, hi, bins
        self.counts = [0] * (bins + 2)  # [underflow, bins…, overflow]
        self.n, self.total, self.min, self.max = 0, 0.0, math.inf, -math.inf

    def add(self, x: float):
        x = float(x)
        if not math.isfinite(x):
            return
        if x < self.lo:
            i = 0
        elif x >= self.hi:
            i = self.bins + 1
        else:
            i = 1 + min(int((x - self.lo) / (self.hi - self.lo) * self.bins), self.bins - 1)
        self.counts[i] += 1
        self.n += 1
        self.total += x
        self.min = min(self.min, x)
        self.max = max(self.max, x)

    def edge(self, i: int) -> float:
        return self.lo + (self.hi - self.lo) * i / self.bins

    def summary(self):
        if self.n == 0:
            return None
        out = {"n": self.n, "mean": r6(self.total / self.n), "min": r6(self.min), "max": r6(self.max),
               "binWidth": r6((self.hi - self.lo) / self.bins), "underflow": self.counts[0],
               "overflow": self.counts[-1]}
        for p in PERCENTILES[1:-1]:
            rank = p / 100 * self.n
            acc, val = 0, None
            for i, c in enumerate(self.counts):
                acc += c
                if acc >= rank and c:
                    val = None if i in (0, self.bins + 1) else r6(min(max(self.edge(i), self.min), self.max))
                    break
            out[f"approxP{p}"] = val
        return out

    def coarse(self, factor: int):
        """In-range counts summed over groups of `factor` bins (bins must be divisible by factor)."""
        inner = self.counts[1:-1]
        return {"edges": [r6(self.edge(i)) for i in range(0, self.bins + 1, factor)],
                "counts": [int(sum(inner[i:i + factor])) for i in range(0, self.bins, factor)]}


def relation_hist(name: str) -> Hist:
    if name in ("scaleRatio", "boxIoU"):
        return Hist(0.0, 1.0001, 200)
    if name == "relativeAxisAngleDeg":
        return Hist(-180.0, 180.0001, 360)
    if name == "chiralityProduct":
        return Hist(-1.5, 1.5, 3)
    if name in ("wristDx", "wristDy"):
        return Hist(-20.0, 20.0, 800)
    return Hist(0.0, 20.0, 400)  # distances in palm scales


def finger_mask(points: np.ndarray) -> str:
    """Index/middle/ring/pinky extended (tip farther from the wrist than PIP × 1.1), e.g. "IM--" (2D, crude)."""
    w = points[ha.WRIST]
    return "".join(letter if np.linalg.norm(points[tip] - w) > 1.1 * np.linalg.norm(points[pip] - w) else "-"
                   for letter, (_mcp, pip, _dip, tip) in zip("IMRP", ha.FINGER_CHAINS[1:]))


def axis_angle_deg(points: np.ndarray) -> float:
    """In-image angle of wrist → middle MCP: 0 = up, +90 = image right (normalized coordinates, aspect NOT corrected)."""
    d = points[ha.MIDDLE_MCP] - points[ha.WRIST]
    return math.degrees(math.atan2(d[0], -d[1]))


def iou_bucket(v: float) -> str:
    return "0" if v <= 0 else "(0,0.1)" if v < 0.1 else "[0.1,0.3)" if v < 0.3 else "[0.3,0.5)" if v < 0.5 else ">=0.5"


TWO_HAND_GEOMETRY_HISTS = {
    "landmarkSetMeanDistOverPalmScale": (0.0, 10.0, 500),  # records with two landmark sets (≈0 ⇒ same hand twice)
    "boxIoU": (0.0, 1.0001, 100),                           # records with two valid boxes
    "unionBoxWidthOverHeight": (0.0, 6.0, 120),             # normalized units (aspect NOT corrected)
    "pairAxisAngleLeftInImageDeg": (-180.0, 180.0001, 72),  # strict pairs; left-in-image hand
    "pairAxisAngleRightInImageDeg": (-180.0, 180.0001, 72),
}


def digest16(*parts: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(p)
    return h.digest()


def quantized(points: np.ndarray) -> bytes:
    return np.floor(points / NEAR_DUPLICATE_GRID).astype(np.int32).tobytes()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- resource safety


class MemoryLimitExceeded(RuntimeError):
    pass


class AlreadyRunning(RuntimeError):
    pass


def peak_rss_bytes():
    """Peak resident set size of this process (bytes), or None where `resource` is unavailable (Windows)."""
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r) if sys.platform == "darwin" else int(r) * 1024  # macOS: bytes, Linux/BSD: KiB


class RssGuard:
    """Aborts the audit once PEAK RSS passes `limit_bytes` (peak ≥ current, so this is conservative)."""

    def __init__(self, limit_bytes):
        self.limit = limit_bytes
        self.supported = peak_rss_bytes() is not None

    def check(self, where: str):
        if not self.limit or not self.supported:
            return
        peak = peak_rss_bytes()
        if peak > self.limit:
            raise MemoryLimitExceeded(f"peak RSS {peak / 2**20:.0f} MiB exceeds the {self.limit / 2**20:.0f} MiB "
                                      f"limit at {where}; aborted before the system comes under memory pressure")


@contextlib.contextmanager
def single_instance(lock_path=None):
    """Refuses to start while another audit holds the lock (flock: released by the OS even on a crash)."""
    try:
        import fcntl
    except ImportError:  # Windows: no advisory lock; the documented rule (one run at a time) still applies
        yield
        return
    path = lock_path or os.path.join(tempfile.gettempdir(), LOCK_NAME)
    fh = open(path, "a")
    try:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AlreadyRunning(f"another HaGRID audit is running (lock {path}); run audits one at a time") from None
        yield
    finally:
        fh.close()


def check_out_path(root, out_path):
    r = os.path.realpath(root)
    o = os.path.realpath(out_path)
    if o == r or o.startswith(r + os.sep):
        raise ValueError(f"output {out_path} is inside the read-only annotations root {root}")


# ------------------------------------------------------------------------------------------------------- audit


def discover(root):
    """Canonical files `<split>/<gesture>.json`; everything else (e.g. .ipynb_checkpoints) is listed as ignored."""
    canonical, ignored = [], []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, fn), root)
            parts = rel.split(os.sep)
            if len(parts) == 2 and parts[0] in ha.SPLITS and fn.endswith(".json") and not fn.startswith("."):
                canonical.append((parts[0], fn[:-5], rel))
            else:
                ignored.append(rel)
    canonical.sort(key=lambda t: (ha.SPLITS.index(t[0]), t[1]))
    return canonical, sorted(ignored)


def new_file_state():
    """Per-file scratch state: digests and counts only (no landmark arrays). Discarded by end_file."""
    return {"userSingle": Counter(), "nearSingle": Counter(), "nearPairs": Counter(), "exact": Counter(),
            "singleWithoutUserId": 0, "pairsWithoutUserId": 0}


class Audit:
    def __init__(self):
        self.schema = Counter()
        self.issues = Counter()
        self.landmark_status = Counter()
        self.label_vocab = Counter()
        self.persons = Counter()
        self.uid_len = Counter()
        self.image_id_format = Counter()
        self.image_id_digests = set()                                  # 8-byte digests (O(records) small ints)
        self.duplicate_image_ids = 0
        self.union_err_max = None
        self.union_err_n = 0
        self.coord_hist = {"x": np.zeros(len(COORD_BINS) + 1, np.int64), "y": np.zeros(len(COORD_BINS) + 1, np.int64)}
        self.coord_min = [np.inf, np.inf]
        self.coord_max = [-np.inf, -np.inf]
        self.hands_outside01 = 0
        self.missing_uid = Counter()                                   # split → records without user_id
        self.src = defaultdict(lambda: defaultdict(Counter))          # source → split → counter
        self.users = defaultdict(set)                                  # split → users (real ids only)
        self.users_src = defaultdict(lambda: defaultdict(set))         # source → split → users (any record)
        self.usable_users = defaultdict(lambda: defaultdict(set))      # label → split → users with usable hand
        self.pair_users = defaultdict(lambda: defaultdict(set))        # source → split → users with strict pair
        self.chirality = defaultdict(Counter)                          # label → {+1,-1,0}
        self.ext_fingers = defaultdict(Counter)                        # label/context → count
        self.ng = Counter()                                            # no_gesture bookkeeping
        self.ng_size_ratio = Hist(0.0, 5.0, 500)
        self.ng_rel_pos = Hist(0.0, 30.0, 600)
        self.relations = defaultdict(dict)                             # source → feature → Hist (strict pairs)
        self.two_hand_hand = defaultdict(Counter)                      # source → per-hand facts
        self.aspect = Hist(-0.5, 2.1, 260)
        self.aspect_high = 0
        self.aspect_user = defaultdict(lambda: [0, 0])                 # user → [probe hands, high-mode hands]
        self.images_per_user_src = Counter()                           # group size → number of (user, file) groups
        self.near_dup = Counter()
        self.identical_within_file = 0
        self.user_records = defaultdict(Counter)                       # split → user → records
        self.meta_keys = Counter()
        self.ng_users = defaultdict(lambda: defaultdict(set))          # dedicated|secondary → split → users
        self.aspect_uidlen = defaultdict(Counter)                      # user_id length → {high, low} probe hands
        self.two_hand_geom = defaultdict(dict)                         # source → name → Hist

    # ---------------------------------------------------------------- per record
    def add(self, split, source, image_id, raw, rec: ha.RecordAnalysis, file_state):
        self.schema[",".join(sorted(raw.keys())) if isinstance(raw, dict) else type(raw).__name__] += 1
        meta = raw.get("meta") if isinstance(raw, dict) else None
        self.meta_keys[",".join(sorted(meta)) if isinstance(meta, dict) else type(meta).__name__] += 1
        for i in rec.issues:
            self.issues[f"{i.split(':')[0]}"] += 1
        self.image_id_format["uuid4" if UUID4.match(image_id) else "other"] += 1
        d = int.from_bytes(hashlib.blake2b(image_id.encode("utf-8"), digest_size=8).digest(), "little")
        if d in self.image_id_digests:
            self.duplicate_image_ids += 1
        self.image_id_digests.add(d)
        c = self.src[source][split]
        if rec.united_bbox_union_error is not None:
            e = rec.united_bbox_union_error
            self.union_err_n += 1
            self.union_err_max = e if self.union_err_max is None else max(self.union_err_max, e)
            c["unitedBboxUnionError" + ("<1e-6" if e < 1e-6 else "<0.01" if e < 0.01 else ">=0.01")] += 1
        # A missing user_id is NOT an identity: such records are counted, never grouped per user.
        uid = sys.intern(rec.user_id) if rec.user_id else None
        if uid is None:
            c["missingUserId"] += 1
            self.missing_uid[split] += 1
        else:
            self.users[split].add(uid)
            self.users_src[source][split].add(uid)
            self.user_records[split][uid] += 1
        self.persons[rec.persons_in_meta if rec.persons_in_meta is not None else "null"] += 1
        self.uid_len[len(rec.user_id or "")] += 1
        c["records"] += 1
        c[f"boxesPerImage={rec.n_boxes}"] += 1
        c["labels=" + "|".join(sorted(rec.labels))] += 1
        c["unitedLabel=" + str(rec.united_label)] += 1
        if rec.persons_in_meta and rec.persons_in_meta > 1:
            c["metaPersons>1"] += 1
        c[f"landmarkedHandsPerImage={sum(h.points is not None for h in rec.hands)}/{rec.n_boxes}"] += 1
        for lab in rec.labels:
            self.label_vocab[lab] += 1
            c[f"boxLabel:{lab}"] += 1

        for h in rec.hands:
            self.landmark_status[h.landmark_status] += 1
            c[f"landmarks:{h.landmark_status}"] += 1
            box_label = rec.labels[h.slot] if h.slot < len(rec.labels) else ""
            if h.points is None:
                c[f"noLandmarks:{box_label}"] += 1
                continue
            self._coords(h.points)
            c[f"association:{h.association}"] += 1
            if h.duplicate:
                c["duplicateLandmarkSets"] += 1
            if not h.palm_frame_ok:
                c[f"palmFrame2dDegenerate:{h.label or box_label}"] += 1
            if not h.usable:
                continue
            c[f"usable:{h.label}"] += 1
            if uid is not None:
                self.usable_users[h.label][split].add(uid)
            else:
                c[f"usableMissingUser:{h.label}"] += 1
            self.chirality[h.label][ha.chirality_2d(h.points)] += 1
            context = h.label if h.label != ha.NO_GESTURE else (
                "no_gesture@dedicated" if source == ha.NO_GESTURE else "no_gesture@secondary")
            self.ext_fingers[context][ha.extended_fingers_2d(h.points)] += 1
            if h.label == source and source in ASPECT_PROBE_SOURCES:
                r = ha.upright_palm_log_ratio(h.points)
                if r is not None:
                    self.aspect.add(r)
                    self.aspect_high += r > ASPECT_MODE_SPLIT
                    self.aspect_uidlen[len(rec.user_id or "")]["high" if r > ASPECT_MODE_SPLIT else "low"] += 1
                    if uid is not None:
                        u = self.aspect_user[uid]
                        u[0] += 1
                        u[1] += r > ASPECT_MODE_SPLIT
            if h.label == source and source != ha.NO_GESTURE and rec.n_boxes == 1:
                if uid is None:
                    file_state["singleWithoutUserId"] += 1
                else:
                    file_state["userSingle"][uid] += 1
                    file_state["nearSingle"][digest16(uid.encode(), quantized(h.points))] += 1
            if rec.n_boxes == 1:
                c[f"usableSingleBox:{h.label}"] += 1
            file_state["exact"][digest16(np.round(h.points, 6).tobytes())] += 1

        self._no_gesture(split, source, uid, rec)
        if rec.united_label is not None or source in ha.CANDIDATE_TWO_HAND + ha.INVESTIGATE:
            self._two_hand(split, source, uid, rec, file_state)

    def _coords(self, pts):
        for axis, name in ((0, "x"), (1, "y")):
            v = pts[:, axis]
            self.coord_hist[name] += np.bincount(np.searchsorted(COORD_BINS, v, side="right"),
                                                 minlength=len(COORD_BINS) + 1)
            self.coord_min[axis] = min(self.coord_min[axis], float(v.min()))
            self.coord_max[axis] = max(self.coord_max[axis], float(v.max()))
        if np.any((pts < 0) | (pts > 1)):
            self.hands_outside01 += 1

    def _no_gesture(self, split, source, uid, rec):
        ctx = "dedicated" if source == ha.NO_GESTURE else "secondary"
        for i, lab in enumerate(rec.labels):
            if lab != ha.NO_GESTURE:
                continue
            self.ng[f"{split}:{ctx}:boxes"] += 1
            h = rec.hands[i] if i < len(rec.hands) else None
            if h is not None and h.points is not None:
                self.ng[f"{split}:{ctx}:withLandmarks"] += 1
        ng_hands = [h for h in rec.usable_hands() if h.label == ha.NO_GESTURE]
        for h in ng_hands:
            self.ng[f"{split}:{ctx}:usable"] += 1
            if uid is None:
                self.ng[f"{split}:{ctx}:usableMissingUser"] += 1
            else:
                self.ng_users[ctx][split].add(uid)
            if np.any((h.points < 0) | (h.points > 1)):
                self.ng[f"{split}:{ctx}:usableTruncated"] += 1
            if rec.persons_in_meta and rec.persons_in_meta > 1:
                self.ng[f"{split}:{ctx}:usableInMultiPersonImage"] += 1
        if ctx == "secondary" and ng_hands:
            self.ng[f"secondaryBySource:{source}:{split}"] += len(ng_hands)
            gesture = [h for h in rec.usable_hands() if h.label == source]
            if len(gesture) == 1:
                g = gesture[0]
                s = max(ha.palm_scale_2d(g.points), 1e-9)
                for h in ng_hands:
                    self.ng_size_ratio.add(ha.palm_scale_2d(h.points) / s)
                    self.ng_rel_pos.add(float(np.linalg.norm(h.points[0] - g.points[0]) / s))

    def _two_hand(self, split, source, uid, rec, file_state):
        t = self.two_hand_hand[source]
        t[f"{split}:records"] += 1
        t[f"{split}:landmarkedHands={sum(h.points is not None for h in rec.hands)}"] += 1
        t[f"{split}:boxes={rec.n_boxes}"] += 1
        t[f"{split}:usableHands={len(rec.usable_hands())}"] += 1
        t[f"{split}:assoc=" + ",".join(h.association for h in rec.hands)] += 1
        if uid is None:
            t[f"{split}:missingUserId"] += 1
        geom = self.two_hand_geom[source]

        def g(name, value):
            if name not in geom:
                geom[name] = Hist(*TWO_HAND_GEOMETRY_HISTS[name])
            geom[name].add(value)

        boxes = [b for b in rec.bboxes if b is not None]
        if len(boxes) == 2 and rec.n_boxes == 2:
            v = ha.iou(*boxes)
            t[f"{split}:boxIoU={iou_bucket(v)}"] += 1
            g("boxIoU", v)
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[0] + b[2] for b in boxes), max(b[1] + b[3] for b in boxes)
            g("unionBoxWidthOverHeight", (x1 - x0) / max(y1 - y0, 1e-9))
        pts = [h.points for h in rec.hands if h.points is not None]
        if len(pts) == 2:
            scale = max(ha.palm_scale_2d(pts[0]), ha.palm_scale_2d(pts[1]), 1e-9)
            g("landmarkSetMeanDistOverPalmScale", float(np.mean(np.linalg.norm(pts[0] - pts[1], axis=1))) / scale)
        for h in rec.hands:
            if h.points is not None:
                t["handsWithLandmarks"] += 1
                t[f"palmFrame2dOk={h.palm_frame_ok}"] += 1
                t[f"extendedFingers={ha.extended_fingers_2d(h.points)}"] += 1
        strict = ha.two_hand_pair(rec)
        lenient = ha.two_hand_pair_lenient(rec)
        if lenient:
            t[f"{split}:pairsLenient"] += 1
        if any(h.duplicate for h in rec.hands):
            t[f"{split}:recordsWithDuplicateLandmarks"] += 1
        if strict:
            t[f"{split}:pairsStrict"] += 1
            if rec.persons_in_meta and rec.persons_in_meta > 1:
                t[f"{split}:pairsStrictMetaPersons>1"] += 1
            g("pairAxisAngleLeftInImageDeg", axis_angle_deg(strict[0].points))
            g("pairAxisAngleRightInImageDeg", axis_angle_deg(strict[1].points))
            t[f"pairFingerMask={finger_mask(strict[0].points)}|{finger_mask(strict[1].points)}"] += 1
            rels = self.relations[source]
            for k, v in ha.pair_relations(*strict).items():
                for name, value in (((f"{k}.{kk}", vv) for kk, vv in v.items()) if isinstance(v, dict) else ((k, v),)):
                    if name not in rels:
                        rels[name] = relation_hist(name.split(".")[0])
                    rels[name].add(value)
            if uid is None:
                file_state["pairsWithoutUserId"] += 1
            else:
                self.pair_users[source][split].add(uid)
                pts = np.concatenate([strict[0].points, strict[1].points])
                file_state["nearPairs"][digest16(uid.encode(), quantized(pts))] += 1

    # ---------------------------------------------------------------- per file
    def end_file(self, split, source, file_state):
        """Folds the per-file digest counters into global counts. Linear in the file's hands; no pairwise work."""
        for size in file_state["userSingle"].values():
            self.images_per_user_src[size] += 1
        for kind, key in (("single", "nearSingle"), ("pairs", "nearPairs")):
            cells = file_state[key]
            self.near_dup[f"{kind}:images"] += sum(cells.values())
            self.near_dup[f"{kind}:imagesSharingGridCellWithSameUser"] += sum(v for v in cells.values() if v > 1)
            self.near_dup[f"{kind}:imagesWithoutUserId"] += file_state[f"{kind}WithoutUserId"]
        self.identical_within_file += sum(v - 1 for v in file_state["exact"].values() if v > 1)

    # ---------------------------------------------------------------- output
    def result(self):
        splits = {}
        for s in ha.SPLITS:
            recs = sum(self.src[g][s]["records"] for g in self.src)
            per_user = Counter(self.user_records[s].values())
            tot = Counter()
            for g in self.src:
                for k, v in self.src[g][s].items():
                    if k.startswith(("boxLabel:", "landmarks:", "usable:", "association:")):
                        tot[k.split(":")[0] if k.startswith(("boxLabel:", "usable:")) else k] += v
            splits[s] = {"records": recs, "users": len(self.users[s]), "missingUserIdRecords": self.missing_uid[s],
                         "recordsPerUser": count_pct(per_user), "totals": counter(tot)}
        overlap = {}
        for i, a in enumerate(ha.SPLITS):
            for b in ha.SPLITS[i + 1:]:
                shared = sorted(self.users[a] & self.users[b])
                overlap[f"{a}&{b}"] = len(shared)
                if shared:
                    overlap[f"{a}&{b}:users"] = {u: {s: sorted(g for g in self.users_src if u in self.users_src[g][s])
                                                     for s in (a, b)} for u in shared}
        triple = sorted(self.users["train"] & self.users["val"] & self.users["test"])
        overlap["train&val&test"] = len(triple)
        if triple:
            overlap["train&val&test:users"] = triple
        association = Counter()
        for g in self.src:
            for s in self.src[g]:
                for k, v in self.src[g][s].items():
                    if k.startswith(("association:", "landmarks:")):
                        association[k] += v

        sources = {}
        for g in sorted(self.src):
            sources[g] = {s: counter(self.src[g][s]) | {"users": len(self.users_src[g][s])}
                          for s in ha.SPLITS if s in self.src[g]}

        v1 = {}
        for cls in ha.CANDIDATE_V1 + ha.INVESTIGATE:
            kind = ("background" if cls in ha.CANDIDATE_BACKGROUND else
                    "twoHand" if cls in ha.CANDIDATE_TWO_HAND or cls in ha.INVESTIGATE else "singleHand")
            entry = {"kind": kind, "sourceFileExists": cls in self.src, "investigateOnly": cls in ha.INVESTIGATE}
            for s in ha.SPLITS:
                usable = sum(self.src[g][s][f"usable:{cls}"] for g in self.src)
                e = {"usableHands": usable, "usableHandUsers": len(self.usable_users[cls][s])}
                if kind == "singleHand":
                    e["usableHandsInOwnFile"] = self.src[cls][s][f"usable:{cls}"] if cls in self.src else 0
                    e["usableHandsInSingleBoxImages"] = self.src[cls][s][f"usableSingleBox:{cls}"] if cls in self.src else 0
                if kind == "twoHand":
                    t = self.two_hand_hand[cls]
                    e |= {"records": t[f"{s}:records"], "pairsStrict": t[f"{s}:pairsStrict"],
                          "pairsLenient": t[f"{s}:pairsLenient"], "pairUsers": len(self.pair_users[cls][s]),
                          "recordsOneHandLandmarked": t[f"{s}:landmarkedHands=1"],
                          "recordsNoHandLandmarked": t[f"{s}:landmarkedHands=0"],
                          "recordsWithDuplicateLandmarks": t[f"{s}:recordsWithDuplicateLandmarks"]}
                if kind == "background":
                    e |= {"dedicatedUsable": self.ng[f"{s}:dedicated:usable"],
                          "secondaryUsable": self.ng[f"{s}:secondary:usable"]}
                entry[s] = e
            v1[cls] = entry

        two_hand = {}
        for g in sorted(self.two_hand_hand):
            two_hand[g] = {"counts": counter(self.two_hand_hand[g]),
                           "relationsStrictPairs": {k: h.summary() for k, h in sorted(self.relations[g].items())},
                           "geometry": {k: h.summary() for k, h in sorted(self.two_hand_geom[g].items())},
                           "geometryHistograms": {k: h.coarse(1 if h.bins <= 72 else h.bins // 50)
                                                  for k, h in sorted(self.two_hand_geom[g].items())}}
        ng_users = {ctx: {s: len(self.ng_users[ctx][s]) for s in ha.SPLITS} for ctx in ("dedicated", "secondary")}
        ng_users["union"] = {s: len(self.ng_users["dedicated"][s] | self.ng_users["secondary"][s]) for s in ha.SPLITS}
        p_high = self.aspect_high / self.aspect.n if self.aspect.n else 0.0
        users4 = [(n, hi) for n, hi in self.aspect_user.values() if n >= 4]
        consistency = {"users": len(users4),
                       "observedSingleModeUsers": sum(1 for n, hi in users4 if hi in (0, n)),
                       "expectedSingleModeUsersIfIndependentOfUser": r6(sum((1 - p_high) ** n + p_high ** n
                                                                            for n, _ in users4)),
                       "meanMajorityModeFraction": r6(np.mean([max(hi, n - hi) / n for n, hi in users4])) if users4 else None}

        per_user = [hi / n for n, hi in self.aspect_user.values() if n >= 4]
        coords = {}
        for axis, name in ((0, "x"), (1, "y")):
            h = self.coord_hist[name]
            cdf = np.cumsum(h) / max(h.sum(), 1)
            edges_full = np.concatenate([[-np.inf], COORD_BINS])
            coords[name] = {"min": r6(self.coord_min[axis]) if h.sum() else None,
                            "max": r6(self.coord_max[axis]) if h.sum() else None,
                            "fractionBelow0": r6(cdf[np.searchsorted(COORD_BINS, 0.0, side="left")]),
                            "fractionAbove1": r6(1 - cdf[np.searchsorted(COORD_BINS, 1.0, side="left")]),
                            "approxPercentiles": {f"p{p}": r6(edges_full[int(np.searchsorted(cdf, p / 100))])
                                                  for p in (1, 5, 50, 95, 99)} if h.sum() else None}
        coords["handsWithAnyCoordOutside01"] = self.hands_outside01

        return {
            "auditVersion": AUDIT_VERSION,
            "thresholds": {"boxMargin": ha.BOX_MARGIN, "minContainment": ha.MIN_CONTAINMENT,
                           "minContainmentMargin": ha.MIN_CONTAINMENT_MARGIN, "minIouMargin": ha.MIN_IOU_MARGIN,
                           "duplicateMeanDistRatio": ha.DUPLICATE_MEAN_DIST_RATIO,
                           "palmFrame": {"minPalmScale": ha.MIN_PALM_SCALE, "minLongAxisRatio": ha.MIN_LONG_AXIS_RATIO,
                                         "minSpreadRatio": ha.MIN_SPREAD_RATIO},
                           "aspectModeSplit": ASPECT_MODE_SPLIT, "nearDuplicateGrid": NEAR_DUPLICATE_GRID},
            "schema": {"recordKeySets": counter(self.schema), "issues": counter(self.issues),
                       "landmarkStatus": counter(self.landmark_status), "boxLabelVocabulary": counter(self.label_vocab),
                       "metaPersons": counter(self.persons), "userIdLength": counter(self.uid_len),
                       "imageIdFormat": counter(self.image_id_format),
                       "duplicateImageIdsAcrossFiles": self.duplicate_image_ids,
                       "unitedBboxVsUnionOfBboxesMaxAbsError": r6(self.union_err_max) if self.union_err_n else None,
                       "unitedBboxRecords": self.union_err_n, "metaKeySets": counter(self.meta_keys)},
            "coordinates": coords,
            "splits": splits,
            "userOverlapBetweenSplits": overlap,
            "landmarkBoxAssociation": counter(association),
            "sources": sources,
            "candidateV1": v1,
            "noGesture": {"counts": dict(sorted(self.ng.items())), "usableHandUsers": ng_users,
                          "secondaryPalmScaleRatioToGestureHand": self.ng_size_ratio.summary(),
                          "secondaryWristDistanceToGestureHandInPalms": self.ng_rel_pos.summary()},
            "twoHand": two_hand,
            "chirality2dOfUsableHands": {k: counter(v) for k, v in sorted(self.chirality.items())},
            "extendedFingers2d": {k: counter(v) for k, v in sorted(self.ext_fingers.items())},
            "aspectProbe": {"sources": list(ASPECT_PROBE_SOURCES), "uprightLogPalmRatio": self.aspect.summary(),
                            "histogram": self.aspect.coarse(10),
                            "fractionHighMode": r6(self.aspect_high / self.aspect.n) if self.aspect.n else None,
                            "usersWith4+Samples": len(per_user),
                            "byUserIdLength": {str(k): counter(v) for k, v in sorted(self.aspect_uidlen.items())},
                            "userConsistency": consistency,
                            "perUserHighModeFractionHistogram": {
                                "edges": [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
                                "counts": [int(c) for c in np.histogram(per_user, bins=[0, .1, .3, .5, .7, .9, 1.0001])[0]]}},
            "temporal": {"imagesPerUserPerSingleHandSource": count_pct(self.images_per_user_src),
                         "nearDuplicateWithinUserAndFile": counter(self.near_dup),
                         "identicalLandmarkSetsWithinFile": self.identical_within_file},
        }


def run(root, out_path, with_hash=True, only=None, splits=None, max_rss_bytes=DEFAULT_MAX_RSS_MB * 2**20,
        log=sys.stderr):
    check_out_path(root, out_path)
    guard = RssGuard(max_rss_bytes)
    if not guard.supported and max_rss_bytes:
        print("warning: peak-RSS guard unavailable on this platform", file=log)
    canonical, ignored = discover(root)
    filtered = bool(only or splits)
    if only:
        canonical = [c for c in canonical if c[1] in only]
    if splits:
        canonical = [c for c in canonical if c[0] in splits]
    audit = Audit()
    files = []
    t0 = time.monotonic()
    for k, (split, source, rel) in enumerate(canonical, 1):
        path = os.path.join(root, rel)
        file_state = new_file_state()
        n = 0
        for image_id, raw in ha.iter_records(path):
            rec = ha.analyze_record(image_id, raw, source)
            audit.add(split, source, image_id, raw, rec, file_state)
            n += 1
            if n % RSS_CHECK_EVERY == 0:
                guard.check(f"{rel} record {n}")
            if n % PROGRESS_EVERY == 0:
                peak = peak_rss_bytes()
                print(f"  {rel}: {n} records, {time.monotonic() - t0:.1f}s"
                      + (f", peak RSS {peak / 2**20:.0f} MiB" if peak else "") + " …", file=log, flush=True)
        audit.end_file(split, source, file_state)
        del file_state
        guard.check(f"end of {rel}")
        entry = {"path": rel, "split": split, "source": source, "bytes": os.path.getsize(path), "records": n}
        if with_hash:
            entry["sha256"] = sha256_file(path)
        files.append(entry)
        peak = peak_rss_bytes()
        print(f"[{k}/{len(canonical)}] {rel}: {n} records, {time.monotonic() - t0:.1f}s elapsed"
              + (f", peak RSS {peak / 2**20:.0f} MiB" if peak else ""), file=log, flush=True)
    ignored_entries = []
    for rel in ignored:
        path = os.path.join(root, rel)
        e = {"path": rel, "bytes": os.path.getsize(path)}
        if with_hash and not filtered:
            e["sha256"] = sha256_file(path)
        ignored_entries.append(e)
    result = {"files": {"canonical": files, "ignored": ignored_entries,
                        "canonicalCount": len(files), "canonicalBytes": sum(f["bytes"] for f in files)}}
    result |= audit.result()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return result


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(repo, "annotations"))
    ap.add_argument("--out", default=os.path.join(repo, "research/hand-gestures/docs/hagrid-v2-audit.json"))
    ap.add_argument("--no-hash", action="store_true", help="skip sha256 of every file")
    ap.add_argument("--only", nargs="*", help="restrict to these source gestures")
    ap.add_argument("--split", nargs="*", choices=ha.SPLITS, help="restrict to these splits")
    ap.add_argument("--max-rss-mb", type=int, default=DEFAULT_MAX_RSS_MB,
                    help=f"abort when peak RSS exceeds this (default {DEFAULT_MAX_RSS_MB}; 0 disables)")
    args = ap.parse_args(argv)
    try:
        check_out_path(args.root, args.out)
    except ValueError as e:
        ap.error(str(e))
    try:
        with single_instance():
            run(args.root, args.out, with_hash=not args.no_hash, only=set(args.only) if args.only else None,
                splits=set(args.split) if args.split else None, max_rss_bytes=args.max_rss_mb * 2**20)
    except (MemoryLimitExceeded, AlreadyRunning) as e:
        print(f"audit aborted: {e}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
