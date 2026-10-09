"""Body Actions V1 samples for training/evaluation (framework-agnostic NumPy; the notebook wraps it for PyTorch).

    ds = BodyActionsV1(DATASET_ROOT)          # contains manifests/ and canonical/
    ds.eval_items("validation")               # deterministic [(recording_id, plan)] — frozen evaluation windows
    draws = ds.training_draws(seed=42)        # frozen recording-balanced random training policy
    rid, plan = draws.draw()
    sample = ds.make_sample(rid, plan)        # dict: positions f32 [30,15,3], mask f32 [30,15], root f32 [30,3],
                                              #       rootMask f32 [30], label int, recording str
    x = frame_features(sample)                # f32 [30, 64] — the notebook's build_frame_features WITHOUT standardization

Chain: CanonicalBody export → window_policy plan (source frames / missing) → Preprocessing V1 (Python port,
bit-identical to TS) → tensors. Standardization is NOT applied here: it is fitted on training draws only, inside the
training notebook, and stored in the checkpoint.
"""
import json
import os
import random

import numpy as np

import canonical_store as cs
import preprocessing_v1 as pp
import window_policy as wp

SPLITS = ("train", "validation", "test")


def _read_json(path):
    with open(path) as fh:
        return json.load(fh)


def _read_list(path):
    with open(path) as fh:
        return fh.read().split()
FEATURES_PER_JOINT = 4
FRAME_FEATURES = 15 * FEATURES_PER_JOINT + 4  # 64 with root


class BodyActionsV1:
    def __init__(self, root, verify_checksums=False):
        self.root = root
        self.store = cs.CanonicalStore(os.path.join(root, "canonical"), verify_checksums=verify_checksums)
        mdir = os.path.join(root, "manifests")
        for name, digest in self.store.export["dataset"]["manifestSha256"].items():
            if cs.sha256_file(os.path.join(mdir, name)) != digest:
                raise cs.IncompatibleExport(f"manifest {name} differs from the one the export was built from")
        self.config = _read_json(os.path.join(mdir, "dataset-config.json"))
        t = self.config["temporal"]
        if (t["T"], t["sourceStride"], t["modelFps"], t["historySeconds"]) != (wp.T, wp.STRIDE, 15, 2):
            raise cs.IncompatibleExport("temporal contract differs from window_policy.py")
        self.classes = _read_json(os.path.join(mdir, "actions.json"))["classes"]
        if [c["index"] for c in self.classes] != list(range(17)):
            raise cs.IncompatibleExport("class indices are not 0..16")
        subset = self.store.export.get("subset")
        self.split_ids = {}
        for s in SPLITS:
            ids = [n for n in _read_list(os.path.join(mdir, f"{s}.txt")) if subset is None or n in subset]
            if sorted(ids) != sorted(self.store.ids(s)):
                raise cs.IncompatibleExport(f"{s}: export and manifest recordings differ")
            self.split_ids[s] = ids
        self._flags = {}

    def label(self, recording_id):
        return self.store.recordings[recording_id]["classIndex"]

    def flags(self, recording_id):
        if recording_id not in self._flags:
            self._flags[recording_id] = self.store.get_recording(recording_id).scale_flags()
        return self._flags[recording_id]

    def eval_items(self, split):
        """Frozen deterministic windows: end-aligned, hop 5; short recordings one window ending at the last frame."""
        return [(rid, plan) for rid in self.split_ids[split] for plan in wp.usable_eval_plans(self.flags(rid))]

    def training_draws(self, seed, split="train", recording_ids=None):
        """Frozen training policy over `split` (or an explicit subset of it, for debugging/tests)."""
        ids = self.split_ids[split] if recording_ids is None else [r for r in self.split_ids[split] if r in set(recording_ids)]
        recs = [dict(id=rid, label=self.label(rid), flags=self.flags(rid)) for rid in ids]
        return TrainingDraws(recs, random.Random(seed))

    def make_sample(self, recording_id, plan):
        rec = self.store.get_recording(recording_id)
        n, pos, mask, root, root_mask = pp.normalize_body_window(*rec.window_arrays(plan))
        if not n["usable"]:
            raise ValueError(f"{recording_id}: window not usable under Preprocessing V1 ({n['reason']})")
        return {"positions": pos, "mask": mask, "root": root, "rootMask": root_mask,
                "label": self.label(recording_id), "recording": recording_id}


class TrainingDraws:
    """Frozen training policy (window_policy.RecordingBalancedSampler) returning (recording_id, plan)."""

    def __init__(self, recs, rng):
        self.recs = recs
        self.sampler = wp.RecordingBalancedSampler(recs, rng)

    def draw(self):
        i, plan = self.sampler.draw()
        return self.recs[i]["id"], plan


def frame_features(sample, use_root=True):
    """[T, 64] = per joint in CanonicalBody order [x, y, z, valid] (15 × 4 = 60), then root [x, y, z, valid].

    Identical ordering to the notebook's build_frame_features (positions·mask then mask per joint)."""
    pos, mask = sample["positions"], sample["mask"]
    T = pos.shape[0]
    joints = np.concatenate([pos * mask[..., None], mask[..., None]], axis=-1).reshape(T, 60)
    if not use_root:
        return joints.astype(np.float32)
    root = np.concatenate([sample["root"] * sample["rootMask"][:, None], sample["rootMask"][:, None]], axis=-1)
    return np.concatenate([joints, root], axis=-1).astype(np.float32)
