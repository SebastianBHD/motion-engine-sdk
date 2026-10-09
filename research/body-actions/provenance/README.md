# Body Actions V1 — training data for Colab (artifact v1)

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
