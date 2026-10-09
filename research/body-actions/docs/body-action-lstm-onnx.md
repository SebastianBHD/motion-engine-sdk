# BodyActionModel LSTM — ONNX export (Body Actions V1)

Exports the selected production candidate — the **best** LSTM checkpoint of the baseline experiment — to ONNX for
ONNX Runtime Web, with verified PyTorch ⇄ ONNX parity. Nothing is retrained; no frozen contract changes (Body Actions
V1 1.0.0, CanonicalBody V1, Preprocessing V1, data bridge, split, checkpoint, architecture).

## 1. Which checkpoint
`MyDrive/puppet-ai/experiments/body-actions-v1/20260930-024201-baseline/checkpoints/best_lstm.pth` — the epoch selected
during training by **validation window-level macro-F1** (not the last epoch). The path is explicit in the notebook
(`EXPERIMENT_DIR`); nothing selects a "latest" run. The metadata records the checkpoint's relative path, SHA-256 and best
epoch, its stored validation metrics, and the final test metrics **read from** `metrics/test_lstm.json` of that
experiment (never recomputed; `null` if that file is absent or came from a smoke run).

## 2. ONNX contract
| | name | shape | dtype |
|---|---|---|---|
| input | `input` | `[B, 30, 64]` — B dynamic | float32 |
| output | `logits` | `[B, 17]` | float32 — raw logits, **no softmax in the graph** |

Opset 17 (standard ops only: LSTM, Gemm, Gather, Where, Range, ReduceMax, …; runs on the ONNX Runtime Web wasm
backend). The graph is `OnnxLSTMExport(LSTMClassifier)`: it derives the per-timestep validity the LSTM needs from the
raw joint-valid columns (3, 7, …, 59) — `valid_t = Σ_j valid_{t,j} > 0`, identical to training's
`frame_validity(mask)` — then runs the 2-layer LSTM (64 → 128) and classifies the top-layer output at the last valid
timestep (Linear 128 → 17). Exporter notes (checked, harmless here): the "LSTM batch ≠ 1" warning — parity passes at
batch 1, 3, 9 and 69; the "negative indices in advanced indexing" warning — the gather indices are `clamp(min=0)` /
`arange`, never negative (a fully missing window is in the parity tests).

## 3. Input encoding and where standardization happens
The consumer builds the 64 features per timestep from the Preprocessing V1 window tensors and applies the checkpoint's
**training-only** statistics **before** ONNX (standardization is not in the graph):
```
for joint j in CanonicalBody V1 order (0..14):   v = mask[t,j] ∈ {0,1}
    f[4j+c] = (positions[t,j,c] − jointMean[j][c]) / jointStd[j][c] · v      c = x,y,z
    f[4j+3] = v                                                               (raw, never standardized)
r = rootMask[t]:  f[60+c] = (root[t,c] − rootMean[c]) / rootStd[c] · r ;  f[63] = r
```
float32 arithmetic in this order (subtract, divide, multiply). `onnx_export.standardized_frame_features` is the NumPy
reference and is tested bit-identical to the notebook's training `build_frame_features`. The statistics
(`inputEncoding.standardization.{jointMean[15][3], jointStd[15][3], rootMean[3], rootStd[3]}`) are those stored in
`best_lstm.pth` (fitted on 20,000 seeded training draws).

## 4. Artifacts (`<EXPERIMENT_DIR>/export/`)
- `body_action_lstm_v1.onnx` (≈ 0.95 MB)
- `body_action_lstm_v1.metadata.json` — JSON primitives only. Fields named like `src/perception/compatibility.ts` `ModelSidecar`
  where they overlap (`modelId`, `modelVersion`, `task: "bodyWindow"`, `bodySchemaVersion`, `preprocessingVersion`,
  `canonicalRateHz: 30`, `modelStride: 2`, `windowLength: 30`, `windowDurationMs: 2000`, `bodyJointOrder`, `inputs`,
  `outputLabels`, `onnxOpset`, `modelHash: "sha256:…"`, `trainingMetadata`) plus `outputs`, `architecture`, `dataset`,
  `classes` (index ↔ NTU code ↔ name), `numClasses`, `T`, `modelRateHz`, `historySeconds`, `featureCount`, `useRoot`,
  `inputEncoding` (layout, raw-valid and frame-validity columns, standardization), `checkpoint`, `metrics.validation`,
  `metrics.test`, `onnx` (file, bytes, opset, ops, dynamic batch) and `parity`.

## 5. Reproduce
Open `research/body-actions/training/body_action_training.ipynb` in Colab with `MODE = "export"` (the default) and the `EXPERIMENT_DIR`
above, then *Run all*: Drive mount → artifact copy + integrity check → load `best_lstm.pth` → compatibility validation →
compact real-validation sanity check → ONNX export → parity → save. Training, standardization, full validation, test and
the overfit check print `[SKIP]`; no optimizer runs. Optional: `RUN_FULL_CHECKPOINT_VALIDATION = True` re-evaluates all
6,818 validation windows and requires the checkpoint's stored metrics to be reproduced (±0.002). The export logic lives in
`research/body-actions/training/onnx_export.py`; the notebook embeds it verbatim (`%%writefile`, checked by a test) because Colab has no
repository checkout.

## 6. Parity validation (fails the export if violated)
checkpoint → rebuilt `LSTMClassifier` (PyTorch, CPU) vs ONNX Runtime (CPU) on the same `[N, 30, 64]`: 61 real validation
windows (the last window of the first 3 validation recordings of every class, plus 10 short recordings whose windows have
missing timesteps) + 8 random shape-sanity inputs, run as one batch and one window at a time. Required: max |Δlogit| ≤ 1e-4
and identical argmax on every real window. Measured on the pipeline validation: max 1.2e-7, mean 1.7e-8. The numbers for the
production checkpoint are written to `metadata.parity` by the Colab run.

## 7. Browser consumption
```
MotionObservation → canonicalBodyFromObservation → CanonicalObservationBuffer
  → buildBodyWindow(…, { length: 30, stride: 2 })            (Preprocessing V1, 2 s at 15 Hz)
  → positions [30,15,3], mask [30,15], root [30,3], rootMask [30]
  → 64 features/timestep + metadata standardization (§3)      → Float32Array(1·30·64)
  → ort.InferenceSession.run({ input: Tensor("float32", data, [1, 30, 64]) }) → logits [1,17]
  → softmax (TypeScript) → classes[argmax], probability
```
**Resolved in the browser integration:** `checkModelCompatibility` now selects the encoded model contract through
`inputEncoding.name = "bodyActionsFrameFeaturesV1"` and validates its shape, statistics, validity columns and output
contract in addition to shared versions/rate/joint order. Sidecars without an encoding retain the four-tensor contract.
Feature encoding and standardization remain outside ONNX. See [browser contract and inspector](../../../docs/perception/body-action-browser.md).

The checkpoint path above is a historical export example. The installed production metadata identifies
`body-actions-v1/20260930-033203-baseline/checkpoints/best_lstm.pth`, best epoch 35; its hash and statistics are authoritative.
