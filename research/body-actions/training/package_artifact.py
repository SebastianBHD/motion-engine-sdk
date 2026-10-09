"""Finish the Body Actions V1 training-data artifact for Google Drive / Colab (after export-canonical.ts).

    python3 research/body-actions/training/package_artifact.py [ARTIFACT_DIR=artifacts/body-actions-v1]

1. copies the exact Python modules into <ARTIFACT_DIR>/python/ (window_policy, preprocessing_v1, canonical_store,
   body_actions_dataset) so Colab runs the code the artifact was validated with;
2. validates MECHANICALLY (no model): opens with checksums, counts per split = frozen contract, every deterministic
   evaluation window of every split builds a finite [30,15,3]/[30,15]/[30,3]/[30] sample and a [30,64] feature
   matrix, and a seeded batch of training draws does too;
3. writes <ARTIFACT_DIR>/artifact.json (sha256 + size of every file) and README.md. Deterministic output.
"""
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import body_actions_dataset as bad  # noqa: E402
import canonical_store as cs  # noqa: E402

MODULES = ["window_policy.py", "preprocessing_v1.py", "canonical_store.py", "body_actions_dataset.py"]
EXPECTED = {"train": 8667, "validation": 2166, "test": 4494}
README = """# Body Actions V1 — training data for Colab (artifact v1)

CanonicalBody V1 frames of the 15,327 frozen Body Actions V1 recordings (NTU RGB+D 60, 17 classes), exported by the
authoritative TypeScript NTU adapter. NOT model windows: windows are chosen by `python/window_policy.py` and
normalized by `python/preprocessing_v1.py` (bit-identical port of Preprocessing V1) at training time.
Standardization is fitted on training draws only, in the notebook.

Upload this whole folder to Google Drive, e.g. `MyDrive/puppet-ai/datasets/body-actions-v1/`, then in Colab:

```python
from google.colab import drive; drive.mount("/content/drive")
DATASET_ROOT = "/content/drive/MyDrive/puppet-ai/datasets/body-actions-v1"
import sys; sys.path.insert(0, DATASET_ROOT + "/python")
import body_actions_dataset as bad
ds = bad.BodyActionsV1(DATASET_ROOT, verify_checksums=True)
rid, plan = ds.training_draws(seed=42).draw()      # frozen training policy
sample = ds.make_sample(rid, plan)                # positions/mask/root/rootMask (float32, T=30) + label 0..16
val = ds.eval_items("validation")                 # deterministic evaluation windows
```
(Copying the folder to `/content` first makes the first shard loads faster than reading from Drive.)

Contents: `artifact.json` (sha256 of every file) · `manifests/` (frozen Body Actions V1 1.0.0) · `canonical/` (export.json,
recordings.json, 10 NPZ shards) · `python/` (loader, window policy, Preprocessing V1 port).
"""


def sha(path):
    return cs.sha256_file(path)


def main(art):
    t0 = time.time()
    os.makedirs(os.path.join(art, "python"), exist_ok=True)
    for m in MODULES:
        shutil.copyfile(os.path.join(HERE, m), os.path.join(art, "python", m))
    ds = bad.BodyActionsV1(art, verify_checksums=True)
    counts = {s: len(ds.split_ids[s]) for s in bad.SPLITS}
    if ds.store.export.get("subset") is None and counts != EXPECTED:
        raise SystemExit(f"counts {counts} ≠ frozen {EXPECTED}")
    windows = {}
    for s in bad.SPLITS:
        items = ds.eval_items(s)
        for rid, plan in items:
            x = bad.frame_features(ds.make_sample(rid, plan))
            if x.shape != (30, 64) or not bool((x == x).all()) or not bool(abs(x).max() < 1e6):
                raise SystemExit(f"bad sample {rid}")
        windows[s] = len(items)
    draws = ds.training_draws(seed=0)
    for _ in range(5000):
        rid, plan = draws.draw()
        if bad.frame_features(ds.make_sample(rid, plan)).shape != (30, 64):
            raise SystemExit("bad training sample")
    with open(os.path.join(art, "README.md"), "w") as fh:
        fh.write(README)
    files = {}
    for dirpath, _, names in os.walk(art):
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, art).replace(os.sep, "/")
            if rel != "artifact.json" and "__pycache__" not in rel:
                files[rel] = {"bytes": os.path.getsize(p), "sha256": sha(p)}
    e = ds.store.export
    doc = {
        "artifact": "body-actions-v1-training-data", "artifactVersion": 1,
        "dataset": {"name": "body-actions", "version": "1.0.0"},
        "canonicalExport": {"format": e["format"], "formatVersion": e["formatVersion"]},
        "contracts": e["contracts"] | {"note": "canonical frames; Preprocessing V1 is applied by python/preprocessing_v1.py"},
        "counts": {"recordings": sum(counts.values()), **counts, "frames": e["counts"]["frames"],
                   "evaluationWindows": windows},
        "python": {"modules": MODULES, "entryPoint": "body_actions_dataset.BodyActionsV1(DATASET_ROOT)"},
        "files": dict(sorted(files.items())),
        "totalBytes": sum(f["bytes"] for f in files.values()),
    }
    with open(os.path.join(art, "artifact.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
        fh.write("\n")
    print(f"packaged {art}: {counts}, eval windows {windows}, {len(files)} files, {doc['totalBytes'] / 1e6:.1f} MB "
          f"({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "artifacts/body-actions-v1")
