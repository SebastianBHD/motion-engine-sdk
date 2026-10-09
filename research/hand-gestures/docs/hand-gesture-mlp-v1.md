# Hand Gestures V1 — static MLP training (first experiment)

Pipeline only (training runs in Google Colab, not locally). Input contract unchanged:
HaGRID → CanonicalHand2D → R1 → static F = 92 float32 → **MLP** → 17 logits. Dataset:
[`hand-gestures-v1-dataset.md`](hand-gestures-v1-dataset.md) (selection `default-v1`), used as-is from Drive.
MLP only: no LSTM / Transformer / temporal windows.

| piece | file |
|---|---|
| contract (17 classes, F = 92 layout, artifact check) | `research/hand-gestures/training/hand_mlp_contract.py` |
| mask-gated normalization (+ ONNX module) | `research/hand-gestures/training/hand_mlp_normalization.py` |
| training-time feature-space augmentation | `research/hand-gestures/training/hand_mlp_augment.py` |
| MLP + inference wrapper | `research/hand-gestures/training/hand_mlp_model.py` |
| metrics (macro, per class, groups, confusions, no_gesture) | `research/hand-gestures/training/hand_mlp_metrics.py` |
| training, selection, freeze, guarded test, checkpoints | `research/hand-gestures/training/hand_mlp_train.py` |
| ONNX export + parity | `research/hand-gestures/training/hand_mlp_onnx.py` |
| Colab notebook (generated; embeds the modules verbatim) | `research/hand-gestures/training/hand_gesture_mlp_training.ipynb` ← `build_hand_gesture_mlp_notebook.py` |
| local end-to-end notebook check (synthetic mini artifact) | `research/hand-gestures/training/validate_hand_gesture_notebook.py` |
| tests | `research/hand-gestures/training/test_hand_mlp.py` |

## Split discipline (enforced by the API)

TRAIN = gradient updates. VAL = early stopping, LR schedule, candidate / augmentation selection. TEST is not loaded
until `final_test()`, which refuses without a frozen `winner.json` (written by `freeze_winner()` with the checkpoint
SHA-256) and refuses a second evaluation.

## Recipe (identical for every candidate)

- **Candidates** (capacity is the only architectural difference): `small` 92→128→64→17 · `medium` 92→256→128→64→17 ·
  `large` 92→512→256→128→17; each hidden layer Linear → BatchNorm1d → ReLU → Dropout(0.1).
- **Augmentation**: `none` vs `conservative` (mirror p = 0.5; one image axis × exp(U(−0.15, 0.15)) ≈ ×0.86–1.16,
  a TEMPORARY range until runtime aspect is calibrated). 3 × 2 = 6 runs, same seed and data order.
- **Normalization** (TRAIN only): masks 42 / 85 / 91 untouched; each continuous column standardized with statistics
  over training rows where its hand / pair is present; absent groups stay 0; std < 1e-6 → 1 (on the real data only
  `A/B.shape.middleMcp.x`, identically 0 by the palm frame). Embedded in the model and in ONNX.
- **Loss**: cross-entropy with bounded sqrt-inverse-frequency class weights from TRAIN counts (max/min 6.4×;
  w = sqrt(N / (K·n_c)), clipped to [0.5, 3], train-weighted mean 1 → timeout 2.24, take_picture 1.46, others
  0.89–1.10). `CLASS_WEIGHTS = "none"` gives plain CE.
- **Optimizer** AdamW lr 1e-3, weight decay 1e-4; batch 1024; ≤ 60 epochs; ReduceLROnPlateau on VAL macro-F1
  (factor 0.5, patience 3, min lr 1e-5); early stopping on VAL macro-F1 (patience 8, min Δ 1e-4); best-VAL checkpoint kept.
- **Selection**: VAL macro-F1 (tie within 1e-4 → fewer parameters). Seed 20261004 (Python, NumPy, PyTorch, CUDA);
  CPU runs repeat exactly, GPU runs are seeded but not forced bit-exact.

## Feature-space augmentation

The artifact holds R1 features only. Mirror and anisotropic scaling are recomputed from F (each hand block = full
wrist-relative shape in palm units + palm axis). This re-derives R1 for augmentation only; it is held to the
TypeScript production path by `tests/fixtures/hand-r1-features-v1/augmentation-parity.json` (TS-recomputed F after
`mirrorCanonicalHand2DFrame` / `scaleCanonicalHand2DFrame`): mirror max |Δ| 1.6e-15, scaling 4.8e-7. Rows whose
scaled palm axis would fail the shared validity rule keep their original features (0.004 % of real rows at the
range limit). VAL / TEST are never augmented.

## Outputs (Drive)

`/content/drive/MyDrive/puppet-ml/hand-gestures-v1/models/mlp-v1[-N]/` (never overwritten):
`config.json`, `candidates/<name>/{best.pth, history.json, val_metrics.json}`, `val_comparison.json`, `curves.png`,
`best_mlp.pth`, `winner.json`, `test_metrics.json`, `export/hand_gesture_mlp_v1.onnx` + `.metadata.json`,
`summary.json`. Checkpoint (`hand-gesture-mlp-checkpoint` v1): model config, state dict (normalization buffers
included), normalization stats, classes + version, dataset identity (artifact, versions, artifact.json SHA-256),
training config, augmentation, class weights, history, VAL metrics, environment.

## ONNX

Decision: **normalization embedded**. `features` float32 [B, 92] (raw R1) → `logits` float32 [B, 17]; dynamic B;
opset 17; legacy exporter. Parity vs PyTorch on VAL rows (one-hand gestures, two-hand gestures, no_gesture): max |Δ|
≤ 1e-4 and 100 % argmax agreement, otherwise the export fails.

## Open question (not solved here)

Single-hand training rows contain only the gesture hand (slot A); a live frame may show two hands during a
single-hand gesture. Runtime routing is decided after this offline baseline.
