"""HaGRIDv2 annotation reader + per-record structural analysis (audit only — no training, no images).

The raw annotations under `annotations/{train,val,test}/<gesture>.json` are treated as an IMMUTABLE dataset:
files are only ever opened read-only, nothing is written next to them.

Empirical schema (spot-checked on real records; audit_hagrid.py counts every deviation):

    { "<image uuid>": {
        "bboxes":         [[x, y, w, h], ...]   normalized to image width/height, top-left origin
        "labels":         ["<gesture>" | "no_gesture", ...]      one per bbox
        "hand_landmarks": [[[x, y] * 21] | [], ...]               one per bbox ([] = no landmarks)
        "united_bbox":    [[x, y, w, h]] | null                  two-hand gestures only (union of the bboxes)
        "united_label":   ["<gesture>"] | null
        "user_id":        "<32 or 64 hex chars>"
        "meta":           {"age": [..] | null, "gender": [..] | null, "race": [..]}
    }, ... }

`hand_landmarks[i]` is NOT guaranteed to belong to `bboxes[i]` (it is swapped in some two-hand records), so
hands are associated to boxes geometrically here; nothing downstream may assume index alignment.

Pure stdlib + numpy (Python ≥ 3.9). Deterministic: no randomness, no clocks.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

SPLITS = ("train", "val", "test")
NO_GESTURE = "no_gesture"
LANDMARK_COUNT = 21
LANDMARK_DIMS = 2
RECORD_KEYS = ("bboxes", "hand_landmarks", "labels", "meta", "united_bbox", "united_label", "user_id")

# Candidate Hand Gestures V1 (NOT frozen). hand_heart2 is audited separately and never merged here.
CANDIDATE_BACKGROUND = ("no_gesture",)
CANDIDATE_SINGLE = ("like", "dislike", "fist", "palm", "peace", "ok", "point", "middle_finger", "rock", "call",
                    "one", "four", "grip")
CANDIDATE_TWO_HAND = ("holy", "hand_heart", "take_picture", "timeout")
CANDIDATE_V1 = CANDIDATE_BACKGROUND + CANDIDATE_SINGLE + CANDIDATE_TWO_HAND
INVESTIGATE = ("hand_heart2",)

# MediaPipe hand topology (the order HaGRID uses; verified geometrically by the audit).
WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 5, 9, 13, 17
FINGER_CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))

# Association / duplicate thresholds (audit heuristics, not a model contract).
BOX_MARGIN = 0.05              # bbox grown by this fraction of its size on every side for containment
MIN_CONTAINMENT = 0.8          # fraction of the 21 landmarks inside the (grown) bbox
MIN_CONTAINMENT_MARGIN = 0.25  # best containment must beat the runner-up by this much …
MIN_IOU_MARGIN = 0.1           # … or, when two boxes both contain the hand, the landmark-extent IoU must decide
DUPLICATE_MEAN_DIST_RATIO = 0.1  # mean landmark distance / palm scale below this ⇒ same detection twice

# Same values as src/perception/constants.ts HAND_NORMALIZATION (applied here to 2D points with z = 0).
MIN_PALM_SCALE = 1e-6
MIN_LONG_AXIS_RATIO = 0.25
MIN_SPREAD_RATIO = 0.15

_WS = " \t\r\n"
_DECODER = json.JSONDecoder()


MAX_PENDING_CHARS = 64 << 20  # a single record never comes close (≈3 KB); beyond this the input is malformed


def iter_records(path: str, chunk_size: int = 1 << 22,
                 max_pending: int = MAX_PENDING_CHARS) -> Iterator[Tuple[str, dict]]:
    """Streams `(image_id, record)` pairs of one top-level JSON object without loading the whole file.

    Memory is bounded by `chunk_size` + one record; an undecodable stretch longer than `max_pending` characters
    (malformed input) raises instead of buffering the rest of the file. The file is opened read-only.
    """
    with open(path, "r", encoding="utf-8") as fh:
        buf = fh.read(chunk_size)
        eof = len(buf) < chunk_size
        pos = _skip_ws(buf, 0)
        if pos >= len(buf) or buf[pos] != "{":
            raise ValueError(f"{path}: top-level value is not an object")
        pos += 1
        first = True
        while True:
            try:
                p = _skip_ws(buf, pos)
                if p < len(buf) and buf[p] == "}":
                    return
                if not first:
                    if p >= len(buf) or buf[p] != ",":
                        raise _NeedMore()
                    p = _skip_ws(buf, p + 1)
                key, p = _decode(buf, p)
                p = _skip_ws(buf, p)
                if p >= len(buf) or buf[p] != ":":
                    raise _NeedMore()
                value, p = _decode(buf, _skip_ws(buf, p + 1))
            except _NeedMore:
                if eof:
                    raise ValueError(f"{path}: truncated or malformed JSON near offset {pos}") from None
                if len(buf) - pos > max_pending:
                    raise ValueError(f"{path}: no decodable record within {max_pending} characters of offset {pos}")
                more = fh.read(chunk_size)
                eof = len(more) < chunk_size
                buf = buf[pos:] + more
                pos = 0
                continue
            if not isinstance(key, str):
                raise ValueError(f"{path}: non-string key")
            yield key, value
            first = False
            pos = p
            if pos > chunk_size:
                buf = buf[pos:]
                pos = 0


class _NeedMore(Exception):
    pass


def _skip_ws(buf: str, pos: int) -> int:
    while pos < len(buf) and buf[pos] in _WS:
        pos += 1
    return pos


def _decode(buf: str, pos: int):
    if pos >= len(buf):
        raise _NeedMore()
    try:
        value, end = _DECODER.raw_decode(buf, pos)
    except json.JSONDecodeError:
        raise _NeedMore() from None
    # A number cut by the chunk boundary decodes as a valid prefix ("0." → 0, "12" of "123"): only accept it when
    # a delimiter follows. (Containers and strings cannot decode partially.)
    if isinstance(value, (int, float)) and (end >= len(buf) or buf[end] not in _WS + ",}]"):
        raise _NeedMore()
    return value, end


# ---------------------------------------------------------------------------------------------- landmarks


def parse_landmarks(raw) -> Tuple[str, Optional[np.ndarray]]:
    """One hand's `hand_landmarks` entry → (status, float64 [21, 2] or None).

    status ∈ ok | empty | notList | wrongCount | wrongDims | nonNumeric | nonFinite
    """
    if not isinstance(raw, list):
        return "notList", None
    if len(raw) == 0:
        return "empty", None
    if len(raw) != LANDMARK_COUNT:
        return "wrongCount", None
    if any(not isinstance(p, list) or len(p) != LANDMARK_DIMS for p in raw):
        return "wrongDims", None
    if any(isinstance(c, bool) or not isinstance(c, (int, float)) for p in raw for c in p):
        return "nonNumeric", None
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return "nonFinite", None
    return "ok", arr


def parse_bbox(raw) -> Optional[Tuple[float, float, float, float]]:
    if (not isinstance(raw, list) or len(raw) != 4
            or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in raw)):
        return None
    x, y, w, h = (float(c) for c in raw)
    if not all(math.isfinite(c) for c in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    return x, y, w, h


def landmark_box(points: np.ndarray) -> Tuple[float, float, float, float]:
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    return float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def palm_scale_2d(points: np.ndarray) -> float:
    """Mean wrist→{index, middle, ring, pinky} MCP distance in normalized image units (aspect NOT corrected)."""
    d = points[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]] - points[WRIST]
    return float(np.mean(np.sqrt(np.sum(d * d, axis=1))))


def chirality_2d(points: np.ndarray) -> int:
    """Sign of (indexMcp − wrist) × (pinkyMcp − wrist) in image axes (x right, y down).

    It is handedness XOR palm-facing-camera (and flips again if the image is mirrored), so it is NOT handedness.
    """
    a = points[INDEX_MCP] - points[WRIST]
    b = points[PINKY_MCP] - points[WRIST]
    z = a[0] * b[1] - a[1] * b[0]
    return 1 if z > 0 else (-1 if z < 0 else 0)


def palm_frame_2d_ok(points: np.ndarray) -> bool:
    """Would src/perception/preprocessing/handNormalization.ts build a palm frame for these points with z = 0?"""
    d = points - points[WRIST]
    n = np.sqrt(np.sum(d * d, axis=1))
    s = (n[INDEX_MCP] + n[MIDDLE_MCP] + n[RING_MCP] + n[PINKY_MCP]) / 4
    if not s >= MIN_PALM_SCALE or not n[MIDDLE_MCP] >= MIN_LONG_AXIS_RATIO * s:
        return False
    y = d[MIDDLE_MCP] / n[MIDDLE_MCP]
    a = d[INDEX_MCP] - d[PINKY_MCP]
    a_perp = a - np.dot(a, y) * y
    return bool(np.sqrt(np.dot(a_perp, a_perp)) >= MIN_SPREAD_RATIO * s)


def extended_fingers_2d(points: np.ndarray) -> int:
    """Crude 2D descriptor: fingers (index…pinky) whose tip is farther from the wrist than its PIP joint × 1.1."""
    w = points[WRIST]
    count = 0
    for mcp, pip, _dip, tip in FINGER_CHAINS[1:]:
        if np.linalg.norm(points[tip] - w) > 1.1 * np.linalg.norm(points[pip] - w):
            count += 1
    return count


def upright_palm_log_ratio(points: np.ndarray, max_tilt_deg: float = 15.0) -> Optional[float]:
    """log(|wrist→middleMcp| / |indexMcp→pinkyMcp|) for hands whose palm axis is within `max_tilt_deg` of image-up.

    For upright hands this ratio scales with the image aspect (W/H) the coordinates were normalized with, so its
    distribution exposes how many different aspects are mixed in the data. None for non-upright hands.
    """
    d9 = points[MIDDLE_MCP] - points[WRIST]
    if math.degrees(abs(math.atan2(d9[0], -d9[1]))) > max_tilt_deg:
        return None
    width = np.linalg.norm(points[PINKY_MCP] - points[INDEX_MCP])
    length = np.linalg.norm(d9)
    if width <= 0 or length <= 0:
        return None
    return float(math.log(length / width))


# ------------------------------------------------------------------------------------------------ records


@dataclass
class HandAnalysis:
    slot: int                       # index in hand_landmarks
    landmark_status: str
    points: Optional[np.ndarray] = None
    association: str = "none"       # own | other | ambiguous | unmatched | none (no landmarks)
    bbox_index: Optional[int] = None  # associated bbox (own/other only)
    label: Optional[str] = None     # labels[bbox_index]
    duplicate: bool = False         # nearly identical to another landmark set of the same record
    palm_frame_ok: bool = False
    usable: bool = False            # ok landmarks ∧ unique association ∧ ¬duplicate ∧ labelled (palm frame NOT required)


@dataclass
class RecordAnalysis:
    image_id: str
    source: str
    user_id: Optional[str]
    issues: List[str] = field(default_factory=list)
    n_boxes: int = 0
    labels: List[str] = field(default_factory=list)
    bboxes: List[Optional[Tuple[float, float, float, float]]] = field(default_factory=list)
    hands: List[HandAnalysis] = field(default_factory=list)
    united_label: Optional[str] = None
    united_bbox_union_error: Optional[float] = None
    persons_in_meta: Optional[int] = None

    def usable_hands(self) -> List[HandAnalysis]:
        return [h for h in self.hands if h.usable]


def analyze_record(image_id: str, rec, source: str) -> RecordAnalysis:
    """Validates one record and associates every landmark set with an annotated bbox."""
    out = RecordAnalysis(image_id=image_id, source=source, user_id=None)
    if not isinstance(rec, dict):
        out.issues.append("recordNotObject")
        return out
    keys = tuple(sorted(rec.keys()))
    if keys != RECORD_KEYS:
        out.issues.append("unexpectedKeys:" + ",".join(keys))
    uid = rec.get("user_id")
    if isinstance(uid, str) and uid:
        out.user_id = uid
    else:
        out.issues.append("missingUserId")

    bboxes_raw = rec.get("bboxes") if isinstance(rec.get("bboxes"), list) else []
    labels_raw = rec.get("labels") if isinstance(rec.get("labels"), list) else []
    lms_raw = rec.get("hand_landmarks") if isinstance(rec.get("hand_landmarks"), list) else []
    if not (len(bboxes_raw) == len(labels_raw) == len(lms_raw)):
        out.issues.append("lengthMismatch")
    if len(bboxes_raw) == 0:
        out.issues.append("noBoxes")
    out.n_boxes = len(bboxes_raw)
    out.bboxes = [parse_bbox(b) for b in bboxes_raw]
    if any(b is None for b in out.bboxes):
        out.issues.append("malformedBbox")
    out.labels = [lab if isinstance(lab, str) and lab else "" for lab in labels_raw]
    if any(lab == "" for lab in out.labels) or len(labels_raw) < len(bboxes_raw):
        out.issues.append("missingLabel")
    if any(lab not in (source, NO_GESTURE, "") for lab in out.labels):
        out.issues.append("foreignLabel")

    ul, ub = rec.get("united_label"), rec.get("united_bbox")
    if ul is not None:
        if isinstance(ul, list) and len(ul) == 1 and isinstance(ul[0], str):
            out.united_label = ul[0]
        else:
            out.issues.append("malformedUnitedLabel")
    if (ul is None) != (ub is None):
        out.issues.append("unitedLabelBboxMismatch")
    if ub is not None:
        box = parse_bbox(ub[0]) if isinstance(ub, list) and len(ub) == 1 else None
        valid = [b for b in out.bboxes if b is not None]
        if box is None:
            out.issues.append("malformedUnitedBbox")
        elif valid:
            x0 = min(b[0] for b in valid)
            y0 = min(b[1] for b in valid)
            x1 = max(b[0] + b[2] for b in valid)
            y1 = max(b[1] + b[3] for b in valid)
            out.united_bbox_union_error = max(abs(box[0] - x0), abs(box[1] - y0),
                                              abs(box[0] + box[2] - x1), abs(box[1] + box[3] - y1))

    meta = rec.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("gender"), list):
        out.persons_in_meta = len(meta["gender"])

    for slot, raw in enumerate(lms_raw):
        status, pts = parse_landmarks(raw)
        hand = HandAnalysis(slot=slot, landmark_status=status, points=pts)
        if pts is not None:
            hand.palm_frame_ok = palm_frame_2d_ok(pts)
        out.hands.append(hand)

    _associate(out)
    _mark_duplicates(out)
    for h in out.hands:
        h.usable = (h.points is not None and h.association in ("own", "other") and not h.duplicate
                    and bool(h.label))
    return out


def containment(points: np.ndarray, box: Sequence[float], margin: float = BOX_MARGIN) -> float:
    x, y, w, h = box
    inside = ((points[:, 0] >= x - margin * w) & (points[:, 0] <= x + w + margin * w)
              & (points[:, 1] >= y - margin * h) & (points[:, 1] <= y + h + margin * h))
    return float(np.mean(inside))


def _associate(out: RecordAnalysis) -> None:
    """Assigns each landmark set to the ONE bbox that contains it (IoU of extents breaks overlapping-box ties).

    own       — contained by its index-aligned bbox (hand_landmarks[i] ↔ bboxes[i])
    other     — unambiguously contained by a DIFFERENT bbox (index alignment broken)
    ambiguous — contained by several boxes with no clear winner, or two landmark sets claim one box
    unmatched — no bbox contains ≥ MIN_CONTAINMENT of the landmarks
    """
    boxes = out.bboxes
    claimed = {}
    for h in out.hands:
        if h.points is None:
            continue
        fits = [containment(h.points, b) if b is not None else 0.0 for b in boxes]
        if not fits or max(fits) < MIN_CONTAINMENT:
            h.association = "unmatched"
            continue
        lm_box = landmark_box(h.points)
        ious = [iou(lm_box, b) if b is not None else 0.0 for b in boxes]
        order = sorted(range(len(fits)), key=lambda j: (-fits[j], -ious[j], j))
        best = order[0]
        if len(order) > 1:
            second = order[1]
            clear = (fits[best] - fits[second] >= MIN_CONTAINMENT_MARGIN
                     or (fits[second] >= MIN_CONTAINMENT and ious[best] - ious[second] >= MIN_IOU_MARGIN))
            if not clear:
                h.association = "ambiguous"
                continue
        h.association = "own" if best == h.slot else "other"
        h.bbox_index = best
        claimed.setdefault(best, []).append(h)
    for hs in claimed.values():  # two landmark sets claiming one bbox: neither is trusted
        if len(hs) > 1:
            for h in hs:
                h.association, h.bbox_index = "ambiguous", None
    for h in out.hands:
        if h.bbox_index is not None and h.bbox_index < len(out.labels):
            h.label = out.labels[h.bbox_index] or None


def _mark_duplicates(out: RecordAnalysis) -> None:
    with_pts = [h for h in out.hands if h.points is not None]
    for i in range(len(with_pts)):
        for j in range(i + 1, len(with_pts)):
            a, b = with_pts[i], with_pts[j]
            scale = max(palm_scale_2d(a.points), palm_scale_2d(b.points), 1e-9)
            mean_dist = float(np.mean(np.sqrt(np.sum((a.points - b.points) ** 2, axis=1))))
            if mean_dist / scale < DUPLICATE_MEAN_DIST_RATIO:
                a.duplicate = b.duplicate = True


def two_hand_pair(rec: RecordAnalysis) -> Optional[Tuple[HandAnalysis, HandAnalysis]]:
    """Both hands of a two-box record usable, associated to DIFFERENT boxes, both labelled the source gesture.

    Ordered by image x of the wrist (left-in-image first) — the only ordering HaGRID supports (no handedness).
    """
    if rec.n_boxes != 2:
        return None
    hs = [h for h in rec.usable_hands() if h.label == rec.source]
    if len(hs) != 2 or hs[0].bbox_index == hs[1].bbox_index:
        return None
    a, b = hs
    return (a, b) if (a.points[WRIST, 0], a.slot) <= (b.points[WRIST, 0], b.slot) else (b, a)


def two_hand_pair_lenient(rec: RecordAnalysis) -> Optional[Tuple[HandAnalysis, HandAnalysis]]:
    """Two-box record whose labels are both the source gesture, with two valid, non-duplicate landmark sets.

    Association to boxes is NOT required (both boxes carry the same label, so it cannot change the label), but the
    pair is not guaranteed to be two physical hands when the boxes overlap (e.g. holy). Same ordering as above.
    """
    if rec.n_boxes != 2 or any(lab != rec.source for lab in rec.labels):
        return None
    hs = [h for h in rec.hands if h.points is not None and not h.duplicate]
    if len(hs) != 2:
        return None
    a, b = hs
    return (a, b) if (a.points[WRIST, 0], a.slot) <= (b.points[WRIST, 0], b.slot) else (b, a)


def pair_relations(a: HandAnalysis, b: HandAnalysis) -> dict:
    """Relational 2D features between two hands (normalized image units; aspect NOT corrected)."""
    sa, sb = palm_scale_2d(a.points), palm_scale_2d(b.points)
    s = (sa + sb) / 2
    wrist = b.points[WRIST] - a.points[WRIST]

    def axis_angle(p):
        d = p[MIDDLE_MCP] - p[WRIST]
        return math.atan2(d[0], -d[1])

    rel = (axis_angle(b.points) - axis_angle(a.points) + math.pi) % (2 * math.pi) - math.pi
    tips = {name: float(np.linalg.norm(a.points[i] - b.points[i]) / s) for name, i in
            (("thumbTip", 4), ("indexTip", 8), ("middleTip", 12), ("pinkyTip", 20))}
    return {
        "wristDistance": float(np.linalg.norm(wrist) / s),
        "wristDx": float(wrist[0] / s),
        "wristDy": float(wrist[1] / s),
        "scaleRatio": float(min(sa, sb) / max(sa, sb)),
        "relativeAxisAngleDeg": math.degrees(rel),
        "tipDistance": tips,
        "minCrossPointDistance": float(np.min(np.sqrt(((a.points[:, None, :] - b.points[None, :, :]) ** 2).sum(-1))) / s),
        "chiralityProduct": chirality_2d(a.points) * chirality_2d(b.points),
        "boxIoU": iou(landmark_box(a.points), landmark_box(b.points)),
    }
