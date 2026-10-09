"""Python port of the BODY part of Preprocessing V1 (PREPROCESSING_VERSION 1).

Authoritative implementation: TypeScript `src/perception/` (spec `docs/perception/phase-1.5.md` §5–§8). This module mirrors it
operation by operation so results are BIT-IDENTICAL (float64 math, float32 only when writing tensors):
  - norms are sqrt(x² + y² + z²) evaluated left to right (never hypot);
  - every sum runs in timestep order starting from 0 (never NumPy pairwise sums);
  - division by the scale (never multiplication by a reciprocal);
  - yaw rotation x' = c·x + s·z, z' = (−s)·x + c·z;
  - median: sort ascending, even count → (lower + upper) / 2.
The only value not guaranteed bit-identical is the metadata `yawRad` (atan2 of different libms may differ by
1 ulp); it never enters a tensor.

Two entry points:
  normalize_body_window(...)  — §6 normalization of T already-selected frames (what Body Actions V1 uses:
                                a window plan selects on-grid NTU frames; see research/body-actions/docs/body-actions-v1.md);
  build_body_window(...)      — the full live/offline path: prepare → 30 Hz grid → resample (≤ 150 ms gap
                                bridging) → normalize (used for the phase-1.5 parity fixtures).
Hands are out of scope for this port.
"""
import math

import numpy as np

CANONICAL_RATE_HZ = 30
MAX_INTERPOLATION_GAP_MS = 150
MIN_SHOULDER_WIDTH_M = 0.15
MAX_SHOULDER_WIDTH_M = 0.7
MIN_SCALE_SAMPLE_FRACTION = 0.5
MIN_YAW_HORIZONTAL_RATIO = 0.2
MIN_ROOT_SAMPLES = 2
J = 15
SHOULDER_CENTER, LEFT_SHOULDER, RIGHT_SHOULDER = 1, 3, 6


def _median(values):
    s = sorted(values)
    n = len(s)
    mid = n >> 1
    return s[mid] if n % 2 == 1 else (s[mid - 1] + s[mid]) / 2


def compute_body_normalization(positions, valid):
    """positions float64 [T,15,3], valid bool [T,15] → normalization metadata (TS computeBodyNormalization)."""
    T = positions.shape[0]
    origins_valid = valid[:, SHOULDER_CENTER]
    widths = []
    sx = sy = sz = 0.0
    for t in range(T):
        if not (valid[t, LEFT_SHOULDER] and valid[t, RIGHT_SHOULDER]):
            continue
        dx = float(positions[t, LEFT_SHOULDER, 0]) - float(positions[t, RIGHT_SHOULDER, 0])
        dy = float(positions[t, LEFT_SHOULDER, 1]) - float(positions[t, RIGHT_SHOULDER, 1])
        dz = float(positions[t, LEFT_SHOULDER, 2]) - float(positions[t, RIGHT_SHOULDER, 2])
        w = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not (w >= MIN_SHOULDER_WIDTH_M and w <= MAX_SHOULDER_WIDTH_M):
            continue
        widths.append(w)
        sx, sy, sz = sx + dx, sy + dy, sz + dz

    def unusable(reason):
        return dict(usable=False, reason=reason, scale=0.0, scaleSampleCount=len(widths), yawEstimated=False,
                    yawCos=1.0, yawSin=0.0, yawRad=0.0, originsValid=origins_valid)

    if T == 0:
        return unusable("empty")
    if len(widths) == 0 or len(widths) < math.ceil(MIN_SCALE_SAMPLE_FRACTION * T):
        return unusable("insufficientScaleSamples")
    scale = _median(widths)
    h = math.sqrt(sx * sx + sz * sz)
    yaw_estimated = h >= MIN_YAW_HORIZONTAL_RATIO * len(widths) * scale
    c = sx / h if yaw_estimated else 1.0
    s = sz / h if yaw_estimated else 0.0
    return dict(usable=True, reason="ok", scale=scale, scaleSampleCount=len(widths), yawEstimated=bool(yaw_estimated),
                yawCos=c, yawSin=s, yawRad=math.atan2(s, c), originsValid=origins_valid)


def _to_body_frame(v, c, s, scale):
    """R(v) / scale for v float64 [..., 3] (elementwise; bit-identical to the TS scalar code)."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    out = np.empty_like(v)
    out[..., 0] = (c * x + s * z) / scale
    out[..., 1] = y / scale
    out[..., 2] = ((-s) * x + c * z) / scale
    return out


def normalize_body_window(positions, valid, translation, translation_valid):
    """TS normalizeBodyWindow. Inputs float64 [T,15,3], bool [T,15], float64 [T,3], bool [T].

    Returns (normalization, positions f32 [T,15,3], mask f32 [T,15], root f32 [T,3], rootMask f32 [T])."""
    positions = np.asarray(positions, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    translation = np.asarray(translation, dtype=np.float64)
    translation_valid = np.asarray(translation_valid, dtype=bool)
    T = positions.shape[0]
    n = compute_body_normalization(positions, valid)
    out_pos = np.zeros((T, J, 3), dtype=np.float32)
    out_mask = np.zeros((T, J), dtype=np.float32)
    out_root = np.zeros((T, 3), dtype=np.float32)
    out_root_mask = np.zeros((T,), dtype=np.float32)
    if not n["usable"]:
        return n, out_pos, out_mask, out_root, out_root_mask
    c, s, scale = n["yawCos"], n["yawSin"], n["scale"]
    ov = n["originsValid"]
    origin = positions[:, SHOULDER_CENTER, :]
    m = valid & ov[:, None]
    local = _to_body_frame(positions - origin[:, None, :], c, s, scale)
    out_pos[m] = local[m].astype(np.float32)
    out_mask[m] = 1.0

    a_valid = ov & translation_valid
    absolute = origin + translation                      # add3, elementwise
    count = int(a_valid.sum())
    if count >= MIN_ROOT_SAMPLES:
        sx = sy = sz = 0.0
        for t in range(T):                               # timestep order from 0
            if a_valid[t]:
                sx, sy, sz = sx + float(absolute[t, 0]), sy + float(absolute[t, 1]), sz + float(absolute[t, 2])
        mean = np.array([sx / count, sy / count, sz / count])
        r = _to_body_frame(absolute - mean, c, s, scale)
        out_root[a_valid] = r[a_valid].astype(np.float32)
        out_root_mask[a_valid] = 1.0
    return n, out_pos, out_mask, out_root, out_root_mask


# ---- temporal part (§5) — used by build_body_window / the phase-1.5 fixtures -------------------------------------
def grid_time_ms(anchor_ms, k, rate_hz=CANONICAL_RATE_HZ):
    return anchor_ms + (k * 1000) / rate_hz


def last_grid_index_at_or_before(anchor_ms, t_ms, rate_hz=CANONICAL_RATE_HZ):
    if not (t_ms >= anchor_ms):
        return -1
    k = math.floor(((t_ms - anchor_ms) * rate_hz) / 1000)
    while grid_time_ms(anchor_ms, k + 1, rate_hz) <= t_ms:
        k += 1
    while k >= 0 and grid_time_ms(anchor_ms, k, rate_hz) > t_ms:
        k -= 1
    return k


def window_grid_indices(end_index, length, stride):
    if not isinstance(end_index, int) or length < 1 or stride < 1:
        return None
    start = end_index - (length - 1) * stride
    return None if start < 0 else [start + i * stride for i in range(length)]


def prepare_sequence(frames):
    """frames: list of dicts {timestampMs, sequenceId, joints:[{position,confidence,valid}]*15, translation}."""
    if not frames:
        return []
    sid = frames[0]["sequenceId"]
    if any(f["sequenceId"] != sid for f in frames):
        raise ValueError("prepare_sequence: mixed sequences; split first")
    order = sorted((i for i, f in enumerate(frames) if math.isfinite(f["timestampMs"])),
                   key=lambda i: (frames[i]["timestampMs"], i))
    out = []
    for i in order:
        if out and out[-1]["timestampMs"] == frames[i]["timestampMs"]:
            out[-1] = frames[i]
        else:
            out.append(frames[i])
    return out


def _find_bracket(times, is_valid, t, max_gap):
    n = len(times)
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) >> 1
        if times[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    lb = lo
    i1 = -1
    i = lb
    while i < n and times[i] - t <= max_gap:
        if is_valid(i):
            i1 = i
            break
        i += 1
    if i1 < 0:
        return None
    i0 = -1
    i = lb if (lb < n and times[lb] == t) else lb - 1
    while i >= 0 and t - times[i] <= max_gap:
        if is_valid(i):
            i0 = i
            break
        i -= 1
    if i0 < 0:
        return None
    gap = times[i1] - times[i0]
    if gap > max_gap:
        return None
    return i0, i1, ((t - times[i0]) / gap if gap > 0 else 0)


def _lerp(a, b, alpha):
    return a + (b - a) * alpha


def _resample_point(times, get, t, max_gap):
    b = _find_bracket(times, lambda i: get(i)["valid"], t, max_gap)
    if b is None:
        return {"position": [0.0, 0.0, 0.0], "confidence": 0.0, "valid": False}
    p0, p1 = get(b[0]), get(b[1])
    return {"position": [_lerp(p0["position"][k], p1["position"][k], b[2]) for k in range(3)],
            "confidence": _lerp(p0["confidence"], p1["confidence"], b[2]), "valid": True}


def resample_body_frames(frames, grid_times, max_gap=MAX_INTERPOLATION_GAP_MS):
    times = [f["timestampMs"] for f in frames]
    return [{"timestampMs": t,
             "joints": [_resample_point(times, lambda i, j=j: frames[i]["joints"][j], t, max_gap) for j in range(J)],
             "translation": _resample_point(times, lambda i: frames[i]["translation"], t, max_gap)}
            for t in grid_times]


def frames_to_arrays(frames):
    pos = np.array([[p["position"] for p in f["joints"]] for f in frames], dtype=np.float64).reshape(len(frames), J, 3)
    val = np.array([[p["valid"] for p in f["joints"]] for f in frames], dtype=bool).reshape(len(frames), J)
    tr = np.array([f["translation"]["position"] for f in frames], dtype=np.float64).reshape(len(frames), 3)
    tv = np.array([f["translation"]["valid"] for f in frames], dtype=bool)
    return pos, val, tr, tv


def build_body_window(frames, anchor_ms, end_index, length, stride):
    """TS buildBodyWindow for body frames (dicts). None when the history is too short."""
    prepared = prepare_sequence(frames)
    idx = window_grid_indices(end_index, length, stride)
    if idx is None:
        return None
    times = [grid_time_ms(anchor_ms, k) for k in idx]
    resampled = resample_body_frames(prepared, times)
    n, pos, mask, root, root_mask = normalize_body_window(*frames_to_arrays(resampled))
    valid_origins = int(n["originsValid"].sum()) if n["usable"] else 0
    return {"gridIndices": idx, "timestampsMs": times, "normalization": n, "fill": valid_origins / len(idx) if idx else 0,
            "positions": pos, "mask": mask, "root": root, "rootMask": root_mask}
