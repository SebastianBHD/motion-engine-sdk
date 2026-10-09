"""ONNX export + PyTorch ↔ ONNX Runtime parity for the frozen Hand Gestures V1 MLP.

Contract (decision: normalization EMBEDDED in the graph, so the runtime feeds raw R1 features and cannot apply
different statistics):
    input  "features"  float32 [B, 92]   raw F = 92 (src/perception/handGestures/model/hand2DFeatures.ts layout)
    output "logits"    float32 [B, 17]   raw logits, class order = src/perception/handGestures/model/contract.ts (softmax by consumer)
B is dynamic; no time axis. Opset 17, legacy (non-dynamo) exporter, constant folding on.
"""
import json
import os

import numpy as np
import torch

from hand_mlp_contract import CLASS_NAMES, FEATURE_SIZE, NUM_CLASSES
from hand_mlp_train import load_checkpoint, sha256_file

ONNX_OPSET = 17
INPUT_NAME = "features"
OUTPUT_NAME = "logits"
PARITY_MAX_ABS = 1e-4


def export_onnx(model, path, opset=ONNX_OPSET):
    model = model.to("cpu").eval()
    dummy = torch.zeros(2, FEATURE_SIZE, dtype=torch.float32)
    dummy[:, 42] = 1.0
    torch.onnx.export(model, (dummy,), path, input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                      dynamic_axes={INPUT_NAME: {0: "B"}, OUTPUT_NAME: {0: "B"}}, opset_version=opset,
                      do_constant_folding=True, dynamo=False)
    return path


def check_onnx(path):
    import onnx
    m = onnx.load(path)
    onnx.checker.check_model(m)

    def dims(v):
        return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]

    ins, outs = list(m.graph.input), list(m.graph.output)
    info = {"inputs": [(i.name, dims(i), i.type.tensor_type.elem_type) for i in ins],
            "outputs": [(o.name, dims(o), o.type.tensor_type.elem_type) for o in outs], "opset": m.opset_import[0].version}
    if [i[0] for i in info["inputs"]] != [INPUT_NAME] or info["inputs"][0][1] != ["B", FEATURE_SIZE] or info["inputs"][0][2] != 1:
        raise ValueError(f"unexpected ONNX input {info['inputs']}")
    if [o[0] for o in info["outputs"]] != [OUTPUT_NAME] or info["outputs"][0][1] != ["B", NUM_CLASSES] or info["outputs"][0][2] != 1:
        raise ValueError(f"unexpected ONNX output {info['outputs']}")
    return info


def check_parity(model, onnx_path, X, max_abs=PARITY_MAX_ABS):
    import onnxruntime as ort
    model = model.to("cpu").eval()
    X = np.ascontiguousarray(X, dtype=np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(X)).numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    got = sess.run([OUTPUT_NAME], {INPUT_NAME: X})[0]
    diff = np.abs(ref - got)
    result = {"n": int(X.shape[0]), "max_abs_diff": float(diff.max()) if diff.size else 0.0, "mean_abs_diff": float(diff.mean()) if diff.size else 0.0,
              "prediction_agreement": float((ref.argmax(1) == got.argmax(1)).mean()) if X.shape[0] else 1.0, "tolerance": max_abs}
    result["passed"] = result["max_abs_diff"] <= max_abs and result["prediction_agreement"] == 1.0
    if not result["passed"]:
        raise AssertionError(f"ONNX parity failed: {result}")
    return result


def parity_samples(X, y, hand_count, per_group=200, seed=0):
    """Representative rows: one-hand gestures, two-hand gestures and no_gesture (deterministic)."""
    rng = np.random.default_rng(seed)
    groups = {"one_hand_gesture": (y >= 1) & (y <= 13), "two_hand": hand_count == 2, "no_gesture": y == 0}
    idx = {k: rng.permutation(np.flatnonzero(m))[:per_group] for k, m in groups.items()}
    rows = np.concatenate([v for v in idx.values()]) if idx else np.zeros(0, np.int64)
    return X[rows], {k: int(len(v)) for k, v in idx.items()}


def export_with_parity(checkpoint_path, out_dir, X_parity, groups, test_metrics=None):
    model, ck = load_checkpoint(checkpoint_path, "cpu")
    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "hand_gesture_mlp_v1.onnx")
    export_onnx(model, onnx_path)
    info = check_onnx(onnx_path)
    parity = check_parity(model, onnx_path, X_parity)
    parity["groups"] = groups
    meta = {"model": "hand-gesture-mlp", "modelVersion": "1.0.0", "onnx": os.path.basename(onnx_path), "onnxSha256": sha256_file(onnx_path),
            "checkpointSha256": sha256_file(checkpoint_path), "opset": info["opset"],
            "input": {"name": INPUT_NAME, "dtype": "float32", "shape": ["B", FEATURE_SIZE], "content": "raw R1 static features (F = 92)"},
            "output": {"name": OUTPUT_NAME, "dtype": "float32", "shape": ["B", NUM_CLASSES], "content": "raw logits; apply softmax"},
            "normalizationEmbedded": True, "normalization": ck["normalization"], "classes": list(CLASS_NAMES),
            "classesVersion": ck["classes_version"], "dataset": ck["dataset"], "modelConfig": ck["model_config"],
            "augmentation": ck["augmentation_preset"], "valMacroF1": ck["val"]["macroF1"], "testMacroF1": None if test_metrics is None else test_metrics["macroF1"],
            "parity": parity}
    with open(os.path.join(out_dir, "hand_gesture_mlp_v1.metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    return onnx_path, meta
