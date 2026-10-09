"""Body diagnostic recordings (browser inspector export, format v1): load, reproduce, measure. DIAGNOSTIC ONLY.

A recording holds the CanonicalBody frames the live runtime consumed and one record per evaluated window.
Reproduction uses ONLY the frozen pipeline:
    frames (timestamp ≤ causal cutoff)  →  preprocessing_v1.build_body_window (bit-identical to TS)
    →  onnx_export.standardized_frame_features (bit-identical to the browser encoder)  →  ONNX
so a recorded `tensorHash` / logits can be checked without the webcam, and EVERY unique window of a recording
(not only those the live cadence inferred) can be evaluated offline.

Causal window rule (src/perception/adapters/CanonicalObservationBuffer.ts::causalBodyWindow): the window ending at grid
index e uses the frames with timestamp ≤ the first observation at or after grid time e.
"""
import json
import math
from pathlib import Path

import numpy as np

import preprocessing_v1 as pp

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "public/models/body-actions-v1/body_action_lstm_v1.onnx"
METADATA = ROOT / "public/models/body-actions-v1/body_action_lstm_v1.metadata.json"
FORMAT = "motion-puppet/body-diagnostic-recording"
T, STRIDE, J = 30, 2, 15
FIRST_FULL_END = (T - 1) * STRIDE
# CANONICAL_BODY_JOINTS indices (src/perception/canonical/canonicalBodySpec.ts)
UPPER = [2, 3, 4, 5, 6, 7, 8]          # head, L shoulder/elbow/wrist, R shoulder/elbow/wrist
LOWER = [0, 9, 10, 11, 12, 13, 14]     # pelvis, L hip/knee/ankle, R hip/knee/ankle
POSE = sorted(UPPER + LOWER)           # shoulderCenter (origin, always 0) excluded


def load_recording(path):
    rec = json.loads(Path(path).read_text())
    if rec.get("format") != FORMAT or rec.get("version") not in (1, 2, 3):
        raise ValueError(f"{path}: not a v1–v3 body diagnostic recording")
    return rec


def tracking_mode(gate):
    """Window gate's TrackingMode; v2 recordings called the same field `captureMode` (identical values)."""
    return gate.get("trackingMode", gate.get("captureMode"))


def _point(a, o):
    return {"position": [a[o], a[o + 1], a[o + 2]], "confidence": a[o + 3], "valid": a[o + 4] == 1}


def expand_frames(session):
    """Compact frames → preprocessing_v1 frame dicts (exact float64 values)."""
    sid = session["sessionId"]
    return [{"timestampMs": f["t"], "sequenceId": sid, "joints": [_point(f["j"], j * 5) for j in range(J)],
             "translation": _point(f["tr"], 0)} for f in session["frames"]]


def fnv1a_float32(array):
    """FNV-1a (32 bit) over little-endian float32 bytes — identical to src/perception/bodyActions/diagnostics/tensorHash.ts."""
    h = 0x811C9DC5
    for b in np.ascontiguousarray(array, dtype="<f4").tobytes():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def causal_cutoff(frames, anchor_ms, end):
    t = pp.grid_time_ms(anchor_ms, end)
    after = [f["timestampMs"] for f in frames if f["timestampMs"] >= t]
    return min(after) if after else None


def build_causal_window(frames, anchor_ms, end, cutoff_ms=None):
    """(window dict | None, cutoff) — TS causalBodyWindow. `cutoff_ms` given → use it (reproduce a record)."""
    cutoff = causal_cutoff(frames, anchor_ms, end) if cutoff_ms is None else cutoff_ms
    if cutoff is None:
        return None, None
    return pp.build_body_window([f for f in frames if f["timestampMs"] <= cutoff], anchor_ms, end, T, STRIDE), cutoff


_STATS = None


def statistics():
    global _STATS
    if _STATS is None:
        meta = json.loads(METADATA.read_text())["inputEncoding"]["standardization"]
        _STATS = {k: np.asarray(meta[f], np.float32) for k, f in
                  [("joint_mean", "jointMean"), ("joint_std", "jointStd"), ("root_mean", "rootMean"), ("root_std", "rootStd")]}
    return _STATS


def encode(window):
    """[30,64] float32 model input via the authoritative training/export encoder."""
    from onnx_export import standardized_frame_features  # imports torch; only needed when encoding
    return standardized_frame_features(window["positions"], window["mask"], window["root"], window["rootMask"], statistics())


class Model:
    def __init__(self, path=MODEL):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.labels = json.loads(METADATA.read_text())["outputLabels"]

    def logits(self, features):
        x = np.asarray(features, np.float32).reshape(-1, T, 64)
        return self.session.run(["logits"], {"input": x})[0]


def softmax(logits):
    z = np.asarray(logits, np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def full_body_clean(window):
    """Clean-history rule of the Body Readiness Gate (bodyReadiness.ts::fullBodyWindowCoverage): every joint and root mask = 1."""
    return bool(window is not None and window["normalization"]["usable"] and (window["mask"] == 1).all() and (window["rootMask"] == 1).all())


def window_status(window):
    if window is None:
        return "input_rejected"
    if not window["normalization"]["usable"]:
        return "preprocessing_rejected"
    if not window["mask"][T - 1].any():
        return "latest_timestep_missing"
    return "ok"


def body_motion(positions, mask, root, root_mask, stride=STRIDE):
    """Mirror of src/perception/bodyActions/diagnostics/bodyMotion.ts (same order of operations, float64)."""
    pos = np.asarray(positions, np.float32).astype(np.float64).reshape(-1, J, 3)
    m = np.asarray(mask, np.float32).reshape(-1, J)
    rt = np.asarray(root, np.float32).astype(np.float64).reshape(-1, 3)
    rm = np.asarray(root_mask, np.float32).reshape(-1)
    n_t = rm.shape[0]
    dt = stride / 30

    def norm(x, y, z):
        return math.sqrt(x * x + y * y + z * z)

    def pooled(joints):
        s, pairs = 0.0, 0
        for j in joints:
            for t in range(1, n_t):
                if m[t, j] != 1 or m[t - 1, j] != 1:
                    continue
                a, b = pos[t, j], pos[t - 1, j]
                s += norm(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))
                pairs += 1
        return s / (pairs * dt) if pairs else None

    root_sum, root_pairs, first, last = 0.0, 0, -1, -1
    for t in range(n_t):
        if rm[t] != 1:
            continue
        if first < 0:
            first = t
        last = t
        if t > 0 and rm[t - 1] == 1:
            root_sum += norm(*(float(rt[t, k]) - float(rt[t - 1, k]) for k in range(3)))
            root_pairs += 1
    std_sum, std_joints = 0.0, 0
    for j in POSE:
        n = 0
        mx = my = mz = 0.0
        for t in range(n_t):
            if m[t, j] == 1:
                mx, my, mz, n = mx + float(pos[t, j, 0]), my + float(pos[t, j, 1]), mz + float(pos[t, j, 2]), n + 1
        if n < 2:
            continue
        mx, my, mz = mx / n, my / n, mz / n
        v = 0.0
        for t in range(n_t):
            if m[t, j] == 1:
                dx, dy, dz = float(pos[t, j, 0]) - mx, float(pos[t, j, 1]) - my, float(pos[t, j, 2]) - mz
                v += dx * dx + dy * dy + dz * dz
        std_sum += math.sqrt(v / n)
        std_joints += 1

    def count(joints):
        return sum(1 for t in range(n_t) for j in joints if m[t, j] == 1)

    def flips(joints):
        return sum(1 for j in joints for t in range(1, n_t) if m[t, j] != m[t - 1, j])

    every = list(range(J))
    return {
        "jointSpeed": pooled(POSE), "upperBodySpeed": pooled(UPPER), "lowerBodySpeed": pooled(LOWER),
        "rootSpeed": root_sum / (root_pairs * dt) if root_pairs else None,
        "rootDisplacement": norm(*(float(rt[last, k]) - float(rt[first, k]) for k in range(3))) if first >= 0 and last > first else None,
        "poseStd": std_sum / std_joints if std_joints else None,
        "jointCompleteness": count(every) / (n_t * J) if n_t else 0,
        "lowerBodyCompleteness": count(LOWER) / (n_t * len(LOWER)) if n_t else 0,
        "rootCompleteness": int((rm == 1).sum()) / n_t if n_t else 0,
        "maskFlips": flips(every), "lowerBodyMaskFlips": flips(LOWER),
    }


def all_window_ends(session):
    """Every even end grid index whose window is fully covered by the RECORDED frames (pre-roll included):
    inside the session, cutoff observation present, and — unless recording began at the session anchor — the
    first timestep's interpolation reach (−150 ms) lies after the first recorded frame."""
    frames = session["frames"]
    if not frames:
        return []
    anchor = session["anchorMs"]
    first = min(f["t"] for f in frames)
    latest = pp.last_grid_index_at_or_before(anchor, max(f["t"] for f in frames))
    ends = range(FIRST_FULL_END, latest - latest % STRIDE + 1, STRIDE)
    return [e for e in ends if first <= anchor or pp.grid_time_ms(anchor, e - FIRST_FULL_END) - pp.MAX_INTERPOLATION_GAP_MS >= first]
