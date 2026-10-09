"""Static hand-gesture MLP (Hand Gestures V1): standardized F = 92 → 17 logits.

Every candidate uses the same block, so capacity is the only difference:
    Linear → BatchNorm1d → ReLU → Dropout(p)        (per hidden layer)   … → Linear(→ 17 logits)
BatchNorm: inputs are standardized tabular features and batches are large (1024), so batch statistics are stable;
in eval mode it is a fixed affine map (folded by the ONNX exporter). No softmax inside: consumers apply it.
"""
import torch
import torch.nn as nn

from hand_mlp_contract import FEATURE_SIZE, NUM_CLASSES
from hand_mlp_normalization import MaskedStandardize

CANDIDATES = {
    "small": {"hidden": [128, 64], "dropout": 0.1},
    "medium": {"hidden": [256, 128, 64], "dropout": 0.1},
    "large": {"hidden": [512, 256, 128], "dropout": 0.1},
}


class HandGestureMLP(nn.Module):
    def __init__(self, hidden, dropout=0.1, input_size=FEATURE_SIZE, num_classes=NUM_CLASSES):
        super().__init__()
        layers, width = [], input_size
        for h in hidden:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, num_classes))
        self.net = nn.Sequential(*layers)
        self.config = {"hidden": list(hidden), "dropout": dropout, "input_size": input_size, "num_classes": num_classes}

    def forward(self, x):            # x: standardized [B, 92]
        return self.net(x)


def build_model(config):
    return HandGestureMLP(config["hidden"], config.get("dropout", 0.1), config.get("input_size", FEATURE_SIZE), config.get("num_classes", NUM_CLASSES))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


class HandGestureInference(nn.Module):
    """Runtime contract: RAW F = 92 float32 [B, 92] → mask-gated standardization → MLP → logits float32 [B, 17]."""

    def __init__(self, mlp, normalization_stats):
        super().__init__()
        self.normalize = MaskedStandardize(normalization_stats)
        self.mlp = mlp

    def forward(self, features):
        return self.mlp(self.normalize(features))
