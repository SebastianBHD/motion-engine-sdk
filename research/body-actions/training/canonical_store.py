"""Loader for the Body Actions V1 CANONICAL export (research/body-actions/dataset/export-canonical.ts).

The export holds CanonicalBody V1 frames of the selected NTU performer per recording — not model windows and
not Preprocessing V1 output. Python never parses raw NTU files: the TypeScript adapter is authoritative.

    store = CanonicalStore("<DATASET_ROOT>/canonical")
    rec = store.get_recording("S001C001P001R001A006")
    rec.positions  float64 [N,15,3] canonical meters (0 where invalid)
    rec.valid      bool    [N,15]
    rec.confidence float64 [N,15]  (1.0 Tracked, 0.75 Inferred, 0 invalid — NTUAdapter V1)
    rec.translation float64 [N,3], rec.translation_valid bool [N], rec.frame_status uint8 [N]
    rec.meta       dict (split, classIndex, ntuAction, subject, setup, camera, replication, view, …)

Shards are loaded lazily, fully into memory, once (≈ 40 MB each); lookups are O(1) array views.
"""
import hashlib
import json
import os

import numpy as np

EXPORT_FORMAT = "body-actions-v1-canonical"
EXPORT_FORMAT_VERSION = 1
BODY_SCHEMA_VERSION = 1
PREPROCESSING_VERSION = 1
DATASET_VERSION = "1.0.0"
JOINT_ORDER = ["pelvis", "shoulderCenter", "head", "leftShoulder", "leftElbow", "leftWrist", "rightShoulder",
               "rightElbow", "rightWrist", "leftHip", "leftKnee", "leftAnkle", "rightHip", "rightKnee", "rightAnkle"]
CONFIDENCE_OF_STATE = np.array([0.0, 0.75, 1.0])
SHARD_ARRAYS = {"recording_ids": None, "frame_offsets": np.int64, "positions": np.float64, "joint_state": np.uint8,
                "translation": np.float64, "translation_valid": np.uint8, "frame_status": np.uint8}
FRAME_STATUS = {0: "observed", 1: "noBody", 2: "selectedBodyAbsent", 3: "bodyNotTracked"}
MIN_SHOULDER_WIDTH_M, MAX_SHOULDER_WIDTH_M = 0.15, 0.7
LEFT_SHOULDER, RIGHT_SHOULDER = 3, 6


class IncompatibleExport(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CanonicalRecording:
    def __init__(self, meta, positions, joint_state, translation, translation_valid, frame_status):
        self.meta = meta
        self.id = meta["id"]
        self.positions = positions
        self.joint_state = joint_state
        self.valid = joint_state > 0
        self.confidence = CONFIDENCE_OF_STATE[joint_state]
        self.translation = translation
        self.translation_valid = translation_valid > 0
        self.frame_status = frame_status

    def __len__(self):
        return self.positions.shape[0]

    def timestamps_ms(self):
        return np.arange(len(self)) * 1000 / 30  # (k * 1000) / 30, as gridTimeMs(0, k)

    def scale_flags(self):
        """Per frame "0" missing · "1" observed without · "2" observed with a Preprocessing V1 shoulder-scale sample."""
        d = self.positions[:, LEFT_SHOULDER, :] - self.positions[:, RIGHT_SHOULDER, :]
        w = np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2])
        ok = self.valid[:, LEFT_SHOULDER] & self.valid[:, RIGHT_SHOULDER] & (w >= MIN_SHOULDER_WIDTH_M) & (w <= MAX_SHOULDER_WIDTH_M)
        codes = np.where(self.frame_status != 0, "0", np.where(ok, "2", "1"))
        return "".join(codes.tolist())

    def window_arrays(self, plan):
        """Inputs of Preprocessing V1 for a window PLAN (source-frame indices or None = missing timestep).

        Returns positions f8 [T,15,3], valid bool [T,15], translation f8 [T,3], translation_valid bool [T]. Missing
        timesteps are all-invalid zeros — exactly the frames the TS pipeline uses for padding."""
        T = len(plan)
        idx = np.array([-1 if k is None else k for k in plan])
        present = idx >= 0
        if np.any(idx >= len(self)):
            raise IndexError(f"{self.id}: plan references a frame beyond {len(self)}")
        pos = np.zeros((T, 15, 3))
        val = np.zeros((T, 15), dtype=bool)
        tr = np.zeros((T, 3))
        tv = np.zeros((T,), dtype=bool)
        src = idx[present]
        pos[present] = self.positions[src]
        val[present] = self.valid[src]
        tr[present] = self.translation[src]
        tv[present] = self.translation_valid[src]
        return pos, val, tr, tv


class CanonicalStore:
    def __init__(self, canonical_dir, verify_checksums=False):
        self.dir = canonical_dir
        with open(os.path.join(canonical_dir, "export.json")) as fh:
            self.export = json.load(fh)
        e = self.export
        if e.get("format") != EXPORT_FORMAT or e.get("formatVersion") != EXPORT_FORMAT_VERSION:
            raise IncompatibleExport(f"format {e.get('format')} v{e.get('formatVersion')} ≠ {EXPORT_FORMAT} v{EXPORT_FORMAT_VERSION}")
        c = e.get("contracts", {})
        if c.get("bodySchemaVersion") != BODY_SCHEMA_VERSION or c.get("preprocessingVersionExpectedByConsumer") != PREPROCESSING_VERSION:
            raise IncompatibleExport(f"contracts {c.get('bodySchemaVersion')}/{c.get('preprocessingVersionExpectedByConsumer')} ≠ {BODY_SCHEMA_VERSION}/{PREPROCESSING_VERSION}")
        if e.get("dataset", {}).get("version") != DATASET_VERSION:
            raise IncompatibleExport(f"dataset version {e.get('dataset', {}).get('version')} ≠ {DATASET_VERSION}")
        if e.get("jointOrder") != JOINT_ORDER:
            raise IncompatibleExport("joint order differs from CanonicalBody V1")
        path = os.path.join(canonical_dir, "recordings.json")
        if verify_checksums and sha256_file(path) != e["recordingsJsonSha256"]:
            raise IncompatibleExport("recordings.json checksum mismatch")
        with open(path) as fh:
            rj = json.load(fh)
        if rj.get("format") != EXPORT_FORMAT or rj.get("formatVersion") != EXPORT_FORMAT_VERSION:
            raise IncompatibleExport("recordings.json format mismatch")
        self.recordings = {r["id"]: r for r in rj["recordings"]}
        if len(self.recordings) != e["counts"]["recordings"]:
            raise IncompatibleExport("recording count differs from export.json")
        self.shards = {s["file"]: s for s in e["shards"]}
        if verify_checksums:
            self.verify_checksums()
        self._loaded = {}

    def verify_checksums(self):
        for s in self.shards.values():
            if sha256_file(os.path.join(self.dir, s["file"])) != s["sha256"]:
                raise IncompatibleExport(f"{s['file']}: checksum mismatch")

    def ids(self, split=None):
        return [r for r, m in self.recordings.items() if split is None or m["split"] == split]

    def _shard(self, file):
        if file not in self._loaded:
            with np.load(os.path.join(self.dir, file), allow_pickle=False) as z:
                arrays = {k: z[k] for k in SHARD_ARRAYS}
            for k, dt in SHARD_ARRAYS.items():
                if dt is not None and arrays[k].dtype != dt:
                    raise IncompatibleExport(f"{file}:{k} dtype {arrays[k].dtype}")
            F = arrays["positions"].shape[0]
            meta = self.shards[file]
            if arrays["positions"].shape != (F, 15, 3) or arrays["joint_state"].shape != (F, 15) or F != meta["frames"]:
                raise IncompatibleExport(f"{file}: shape mismatch")
            if len(arrays["recording_ids"]) != meta["recordings"] or arrays["frame_offsets"][-1] != F:
                raise IncompatibleExport(f"{file}: index mismatch")
            if arrays["joint_state"].max(initial=0) > 2 or arrays["frame_status"].max(initial=0) > 3:
                raise IncompatibleExport(f"{file}: unknown state codes")
            self._loaded[file] = arrays
        return self._loaded[file]

    def get_recording(self, recording_id):
        meta = self.recordings[recording_id]
        a = self._shard(meta["shard"])
        row = meta["row"]
        if a["recording_ids"][row] != recording_id:
            raise IncompatibleExport(f"{recording_id}: shard row holds {a['recording_ids'][row]}")
        lo, hi = int(a["frame_offsets"][row]), int(a["frame_offsets"][row + 1])
        if lo != meta["frameOffset"] or hi - lo != meta["frames"]:
            raise IncompatibleExport(f"{recording_id}: frame range mismatch")
        return CanonicalRecording(meta, a["positions"][lo:hi], a["joint_state"][lo:hi], a["translation"][lo:hi],
                                  a["translation_valid"][lo:hi], a["frame_status"][lo:hi])
