"""Reference loader for the Hand Gestures V1 static feature artifact (NumPy only; no training code).

    import hand_gestures_v1_dataset as hg
    ds = hg.load_split(ROOT, "train", selection="default-v1")   # ROOT = the artifact folder
    ds.X            # float32 [N, 92]   (static R1 features, F = 92)
    ds.y            # int64   [N]       (class id 0..16, see ds.class_names)
    ds.sample_ids   # list[str]         (manifest sampleId of every row → traceable to the HaGRID record)
    ds.rows         # int64   [N]       (row indices in features/<split>.npz and manifest/<split>.jsonl.gz)
    hg.print_counts(ds)

`selection=None` returns every eligible row (all no_gesture candidates included). Nothing here trains,
augments or batches; that belongs to the training notebook.
"""
import gzip
import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np

FEATURE_SIZE = 92
SPLITS = ("train", "val", "test")
PROVENANCES = ("gesture", "dedicated_no_gesture", "secondary_no_gesture")


@dataclass
class HandGestureSplit:
    split: str
    X: np.ndarray
    y: np.ndarray
    rows: np.ndarray
    provenance: np.ndarray
    hand_count: np.ndarray
    sample_ids: list
    class_names: list
    artifact: dict


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def verify_checksums(root):
    """Raises if any file listed in artifact.json is missing or differs."""
    artifact = _read_json(os.path.join(root, "artifact.json"))
    for rel, info in artifact["files"].items():
        h = hashlib.sha256()
        with open(os.path.join(root, rel), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != info["sha256"]:
            raise ValueError(f"checksum mismatch: {rel}")
    return artifact


def load_split(root, split, selection="default-v1", check_manifest=True):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    artifact = _read_json(os.path.join(root, "artifact.json"))
    if artifact["contracts"]["features"]["size"] != FEATURE_SIZE:
        raise ValueError("unexpected feature size in artifact.json")
    with np.load(os.path.join(root, "features", f"{split}.npz"), allow_pickle=False) as z:
        X, y, prov, hands = z["X"], z["y"], z["provenance"], z["handCount"]
    n = X.shape[0]
    if X.dtype != np.float32 or X.ndim != 2 or X.shape[1] != FEATURE_SIZE:
        raise ValueError(f"X must be float32 [N, {FEATURE_SIZE}], got {X.dtype} {X.shape}")
    if y.dtype != np.int64 or y.shape != (n,) or prov.shape != (n,) or hands.shape != (n,):
        raise ValueError("y / provenance / handCount shapes or dtypes do not match X")
    if not np.isfinite(X).all():
        raise ValueError("non-finite feature values")
    with gzip.open(os.path.join(root, "manifest", f"{split}.jsonl.gz"), "rt", encoding="utf-8") as fh:
        manifest = [json.loads(line) for line in fh]
    if len(manifest) != n:
        raise ValueError(f"manifest has {len(manifest)} rows, features {n}")
    if check_manifest:
        ids = np.fromiter((m["classId"] for m in manifest), dtype=np.int64, count=n)
        order = np.fromiter((m["row"] for m in manifest), dtype=np.int64, count=n)
        if not (np.array_equal(ids, y) and np.array_equal(order, np.arange(n))):
            raise ValueError("manifest rows do not match feature rows")
    rows = np.arange(n, dtype=np.int64)
    if selection is not None:
        with np.load(os.path.join(root, "selections", f"{selection}.npz"), allow_pickle=False) as z:
            rows = z[split].astype(np.int64)
        if rows.size and (rows.min() < 0 or rows.max() >= n or np.any(np.diff(rows) <= 0)):
            raise ValueError("selection indices must be ascending and within range")
    class_names = [c["name"] for c in artifact["policy"]["classes"]]
    return HandGestureSplit(
        split=split,
        X=X[rows],
        y=y[rows],
        rows=rows,
        provenance=prov[rows],
        hand_count=hands[rows],
        sample_ids=[manifest[i]["sampleId"] for i in rows],
        class_names=class_names,
        artifact=artifact,
    )


def print_counts(ds):
    print(f"{ds.split}: X {ds.X.shape} {ds.X.dtype}, y {ds.y.shape} {ds.y.dtype}")
    counts = np.bincount(ds.y, minlength=len(ds.class_names))
    for i, name in enumerate(ds.class_names):
        print(f"  {i:2d} {name:14s} {counts[i]}")
    for code, name in enumerate(PROVENANCES):
        print(f"  provenance {name}: {int((ds.provenance == code).sum())}")
