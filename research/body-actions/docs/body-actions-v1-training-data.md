# Body Actions V1 → Python training data (canonical export + Python Preprocessing V1)

Bridges the frozen TypeScript pipeline to Python/Colab **without changing any frozen semantics** (Body Actions V1 1.0.0,
CanonicalBody V1, NTUAdapter V1, Preprocessing V1, window policy). Nothing is trained here.

```
RAW NTU (.skeleton) ─► [TypeScript, authoritative] parser → NTUAdapter V1 → CanonicalBody frames
      research/body-actions/dataset/export-canonical.ts  (once, deterministic)
                     ─► artifact: canonical NPZ shards + frozen manifests + Python modules
[Python] canonical_store → window_policy plan (source frames / missing) → preprocessing_v1 (bit-identical port)
      → tensors {positions [30,15,3], mask [30,15], root [30,3], rootMask [30]} → frame features [30, 64] → MLP / LSTM
```
Python never parses NTU. The export is **CanonicalBody data, not Preprocessing V1 output** (no windows, scale, yaw or
standardization); windows are sampled and normalized at training time.

## 1. Artifact (`artifacts/body-actions-v1/`, gitignored — upload the whole folder)
| path | content |
|---|---|
| `artifact.json` | artifact version, contracts, counts, evaluation-window counts, **sha256 + size of every file** |
| `README.md` | Colab usage |
| `manifests/` | byte copies of the frozen `research/body-actions/manifests/` files (sha256 recorded in `canonical/export.json`) |
| `canonical/export.json` | format `body-actions-v1-canonical` v1, dataset 1.0.0, CanonicalBody schema 1, Preprocessing V1 expected by the consumer, NTUAdapter V1 policy (confidences, selection thresholds, 25→15 mapping, axes), joint order, class mapping, counts, shard list with sha256 |
| `canonical/recordings.json` | per recording: split, shard, row, frame offset/count, class index, NTU action/subject/setup/camera/replication, view, selected Kinect body id + basis, missing frames, Inferred fraction |
| `canonical/{train-00..04-of-05, validation-00..01-of-02, test-00..02-of-03}.npz` | 10 shards, recordings in manifest order |
| `python/` | `window_policy.py` (frozen), `preprocessing_v1.py`, `canonical_store.py`, `body_actions_dataset.py` |

Shard arrays (NumPy `.npz`, DEFLATE, no pickles): `recording_ids <U20 [R]`, `frame_offsets <i8 [R+1]`,
`positions <f8 [F,15,3]` (canonical meters; 0 where invalid), `joint_state |u1 [F,15]` (0 invalid · 1 Inferred valid =
confidence 0.75 · 2 Tracked valid = 1.0 — exactly the adapter's (valid, confidence) pairs), `translation <f8 [F,3]`
((0,0,0) = camera origin), `translation_valid |u1 [F]`, `frame_status |u1 [F]` (0 observed · 1 noBody ·
2 selectedBodyAbsent · 3 bodyNotTracked; such frames are all-invalid). Timestamp = row · 1000/30 ms, sequenceId =
recording id. **Why float64 positions**: they are the adapter's exact values (JS numbers); keeping them makes Python
windows bit-identical to the TS pipeline. Tensors are float32 as in the ML contract.
**Why NPZ shards**: one `numpy.load` per ≈ 36 MB shard (10 files, not 15,327, not one 340 MB blob), portable, no
custom reader, deterministic bytes.

## 2. Numbers (full export)
15,327 recordings (train 8,667 · validation 2,166 · test 4,494 — equal to the frozen manifests), 1,056,805 frames
(555 missing-body frames), 10 shards, **340 MB stored** (424 MB of arrays uncompressed; float64 coordinates deflate
poorly), 357 MB with manifests/code, vs **14.48 GB** raw NTU text. Export 14–17 s (9 worker threads); byte-identical
on re-export. Colab-side: open + verify all checksums ≈ 0.2 s (local disk), a shard load ≈ 0.1 s, then O(1) lookups
(≈ 0.05 ms) and ≈ 0.1 ms per preprocessed sample; everything fits in memory (≈ 0.45 GB). The only obvious
bottleneck is reading from a mounted Drive: copy the folder to `/content` first.

## 3. Python Preprocessing V1 (`preprocessing_v1.py`)
A port, not a redesign: `normalize_body_window` (§6: scale, yaw, local pose, root) and `build_body_window`
(§5 prepare → grid → resample with the 150 ms gap rule → §6). Mirrors TS operation by operation: float64, `sqrt(x²+y²+z²)`,
sums in timestep order from 0 (no NumPy pairwise sums), division by the scale, `x' = c·x + s·z`, `z' = (−s)·x + c·z`,
float32 only when writing tensors. Constants checked against `tests/fixtures/preprocessing-v1/contract.json`.

**Parity (tolerance: none — bit-identical float32 required)**
- all 14 body fixtures of `tests/fixtures/preprocessing-v1` (13 `bodyWindow` + 1 `bodySequences`, incl. resampling, gaps, stride 2,
  irregular timestamps, missing arm, upper-only): tensors, masks, grid indices, `scale`, `yawCos`, `yawSin`, `fill`
  exactly equal; `yawRad` (metadata, atan2 of different libms) checked to 1e-15 and is equal in practice;
- 29 real NTU windows (`tests/fixtures/body-actions/ntu-parity-windows.json` + 7-recording sample export): frontal, passing
  profile, short (57 frames, padded), Inferred-heavy falling (59 % Inferred), missing-body frame, bending (pick up),
  Kinect jump — evaluation and crop plans — bit-identical;
- **full dataset**: every deterministic evaluation window + 2 crop plans (leading/trailing missing, stride phase 1) of
  all 15,327 recordings = **80,215 real windows (79,021 usable): 0 mismatches** of the CRC-32 of the float32 output
  bytes + usable flag (`export-parity.ts` → `validate_parity.py`). Python reads the export while TS reads its
  in-memory adapter output, so this also proves the export lossless. Maximum observed difference: **0**.
- Python-derived shoulder-scale flags equal the frozen TS flags for all 15,327 recordings (0 mismatches).

Note (no change made): Body Actions V1 windows are **direct selections of on-grid source frames** (frozen:
"frames the adapter marked missing stay missing"), normalized by §6. The full live path (`buildBodyWindow`)
would additionally bridge ≤ 150 ms gaps; on complete evaluation windows the two differ in **10 of 44,937** (0.02 %),
all windows containing an adapter-missing frame.

## 4. Loader / dataset API (`body_actions_dataset.py`)
```python
ds = BodyActionsV1(DATASET_ROOT, verify_checksums=True)   # checks format, versions, joint order, manifest sha256,
                                                          # temporal contract, class indices, split membership
ds.split_ids["train"]                  # frozen manifest order
ds.store.get_recording(rid)            # CanonicalRecording: positions, valid, confidence, translation(_valid), frame_status, meta
ds.eval_items("validation")            # deterministic [(rid, plan)] (end-aligned, hop 5; short → one padded window)
draws = ds.training_draws(seed=42)     # frozen RecordingBalancedSampler; draws.draw() → (rid, plan)
s = ds.make_sample(rid, plan)          # {positions f32[30,15,3], mask f32[30,15], root f32[30,3], rootMask f32[30], label, recording}
frame_features(s)                      # f32 [30, 64] (no standardization)
```
`make_sample` raises for a window Preprocessing V1 rejects (never returns zeros as a sample). Evaluation windows per
split: train 25,491 · validation 6,818 · test 16,813 (= `statistics.json`).

**Feature order (64 per timestep)**: for joint j = 0..14 in CanonicalBody order (pelvis, shoulderCenter, head,
leftShoulder, leftElbow, leftWrist, rightShoulder, rightElbow, rightWrist, leftHip, leftKnee, leftAnkle, rightHip,
rightKnee, rightAnkle): `[x·valid, y·valid, z·valid, valid]` at columns 4j..4j+3; then root `[x·m, y·m, z·m, m]`
at 60..63 — the notebook's `build_frame_features` order.

## 5. Standardization boundary
Nothing is standardized in the export or the loader. The notebook keeps fitting per-joint/root mean and std on
**training draws only** and stores them in the checkpoint.

## 6. Google Drive / Colab
Upload the folder `artifacts/body-actions-v1/` (25 files, 357 MB) to e.g. `MyDrive/puppet-ai/datasets/body-actions-v1/`:
`artifact.json`, `README.md`, `manifests/*` (8), `canonical/export.json`, `canonical/recordings.json`,
`canonical/*.npz` (10), `python/*.py` (4). In the notebook: `DATASET_ROOT = "/content/drive/MyDrive/puppet-ai/datasets/body-actions-v1"`,
`sys.path.insert(0, DATASET_ROOT + "/python")`. No developer paths are stored anywhere in the artifact.

## 7. Next phase — exactly what the notebook must replace
Replace only section 6 (dataset) and the TEMPORARY configuration values:
- config: `NUM_CLASSES = 17`, `CLASS_NAMES` from `manifests/actions.json`, `WINDOW_FRAMES = 30` (15 Hz, stride 2 — no
  longer a placeholder), `DATASET_ROOT`, draws per epoch (e.g. one draw per training recording per epoch);
- remove `SyntheticBodyDataset`; add a PyTorch `IterableDataset`/`Dataset` that yields `ds.make_sample(*draws.draw())`
  for training (seeded; per-worker seeds if `num_workers > 0`) and the fixed `ds.eval_items(split)` list for
  validation/test, returning the same dict keys (`positions`, `mask`, `root`, `rootMask`, `label`);
- feature statistics: `compute_feature_stats` over a fixed, seeded set of **training draws** (never validation/test);
- evaluation: report per-window metrics and per-recording metrics (mean of window logits per recording);
- unchanged: `build_frame_features`, `frame_validity`, `MLPClassifier`, `LSTMClassifier`, loss, AdamW, training loop,
  metrics, confusion matrix, checkpoint save/load (add `dataset: "body-actions-v1@1.0.0"` and the artifact sha256).

## 8. Reproduce / verify
```
node research/shared/run-ts.mjs research/body-actions/dataset/export-canonical.ts          # → artifacts/body-actions-v1
python3 research/body-actions/training/package_artifact.py                                    # code copy + validation + artifact.json
node research/shared/run-ts.mjs research/body-actions/dataset/export-parity.ts             # TS digests (tmp)
python3 research/body-actions/training/validate_parity.py artifacts/body-actions-v1 tmp/ntu_investigation/body_actions/parity_digests.jsonl.gz
python3 -m unittest discover -s research/body-actions/training                                # 32 tests
```
