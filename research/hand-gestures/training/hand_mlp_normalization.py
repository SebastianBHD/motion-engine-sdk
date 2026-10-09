"""Mask-gated feature standardization for the static hand-gesture MLP.

Policy (statistics from TRAIN rows only):
  - the three binary masks (columns 42, 85, 91) are never transformed;
  - every continuous column belongs to exactly one gated group (slot A, slot B, pair) whose mask says whether the
    values are real. Mean / std of a column are computed ONLY over training rows where its gate is 1, so the zeros of
    absent hands / pairs do not distort the statistics of real values;
  - transform: x' = gate · (x − mean) / std  → an absent group stays exactly 0, masks stay 0/1;
  - std below STD_FLOOR (e.g. middleMcp local x, which is identically 0 by construction of the palm frame) is
    replaced by 1, so constant columns map to 0 instead of exploding;
  - a gate with no training rows at all (impossible for V1, guarded anyway) gives mean 0 / std 1.
The same parameters are embedded in the exported ONNX graph (MaskedStandardize), so the runtime feeds raw F = 92.
"""
import numpy as np
import torch
import torch.nn as nn

from hand_mlp_contract import FEATURE_SIZE, GATED_GROUPS, MASK_COLUMNS

STD_FLOOR = 1e-6


def gate_index():
    """Column → gating mask column (or -1 for the mask columns themselves)."""
    gate = np.full(FEATURE_SIZE, -1, dtype=np.int64)
    for start, end, mask in GATED_GROUPS:
        gate[start:end] = mask
    assert all(gate[m] == -1 for m in MASK_COLUMNS)
    assert (gate >= 0).sum() + len(MASK_COLUMNS) == FEATURE_SIZE
    return gate


def fit_normalization(X_train):
    """float64 masked statistics from TRAIN features [N, 92] → dict(mean, std, gate, counts) (JSON-serializable)."""
    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != FEATURE_SIZE:
        raise ValueError(f"expected [N, {FEATURE_SIZE}]")
    gate = gate_index()
    mean = np.zeros(FEATURE_SIZE)
    std = np.ones(FEATURE_SIZE)
    counts = np.zeros(FEATURE_SIZE, dtype=np.int64)
    for start, end, mask in GATED_GROUPS:
        rows = X[:, mask] == 1.0
        counts[start:end] = int(rows.sum())
        if rows.any():
            block = X[rows, start:end]
            mean[start:end] = block.mean(axis=0)
            s = block.std(axis=0)
            std[start:end] = np.where(s < STD_FLOOR, 1.0, s)
    for m in MASK_COLUMNS:
        mean[m], std[m] = 0.0, 1.0
    return {"policy": "mask-gated-standardization-v1", "mean": mean.tolist(), "std": std.tolist(), "gate": gate.tolist(),
            "count": counts.tolist(), "stdFloor": STD_FLOOR, "fittedOn": "train"}


def apply_normalization_np(X, stats):
    X = np.asarray(X, dtype=np.float32)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    inv = (1.0 / np.asarray(stats["std"], dtype=np.float64)).astype(np.float32)
    gate = np.asarray(stats["gate"])
    out = X.copy()
    cont = gate >= 0
    out[:, cont] = X[:, gate[cont]] * (X[:, cont] - mean[cont]) * inv[cont]
    return out


class MaskedStandardize(nn.Module):
    """x' = gate · (x − mean) · invStd on continuous columns; mask columns copied. Exportable to ONNX."""

    def __init__(self, stats):
        super().__init__()
        gate = np.asarray(stats["gate"], dtype=np.int64)
        cont = gate >= 0
        mean = np.asarray(stats["mean"], dtype=np.float32)
        inv = (1.0 / np.asarray(stats["std"], dtype=np.float64)).astype(np.float32)
        # Mask columns get mean 0, invStd 1 and gating factor 1 (see forward): they pass through unchanged.
        gate_cols = np.where(cont, gate, 0)
        self.register_buffer("mean", torch.from_numpy(np.where(cont, mean, 0.0).astype(np.float32)))
        self.register_buffer("inv_std", torch.from_numpy(np.where(cont, inv, 1.0).astype(np.float32)))
        self.register_buffer("gate_cols", torch.from_numpy(gate_cols))
        self.register_buffer("is_continuous", torch.from_numpy(cont.astype(np.float32)))

    def forward(self, x):
        g = torch.index_select(x, 1, self.gate_cols)                      # gating mask value per column
        g = g * self.is_continuous + (1.0 - self.is_continuous)           # mask columns: factor 1
        return (x - self.mean) * self.inv_std * g
