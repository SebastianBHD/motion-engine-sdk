"""Body Actions V1 — ONNX export of the trained BodyActionModel LSTM (single source; embedded verbatim in the notebook).

    checkpoint best_lstm.pth ──► validate_lstm_checkpoint ──► LSTMClassifier (notebook class) + state_dict
        ──► OnnxLSTMExport (derives frame validity from the raw valid columns) ──► ONNX (opset 17)
        ──► onnx.checker + ONNX Runtime CPU parity vs PyTorch (fails loudly) ──► .onnx + .metadata.json

ONNX contract: input "input" float32 [B, 30, 64] (STANDARDIZED frame features, layout below) → output "logits"
float32 [B, 17] (raw logits; softmax is applied by the consumer). B is dynamic. Standardization is NOT in the graph:
the consumer applies the checkpoint's training statistics (exported in the metadata) exactly like
`standardized_frame_features` below; validity columns stay raw 0/1.

Feature layout per timestep (64): for joint j = 0..14 in CanonicalBody V1 order, columns 4j..4j+3 =
[(x−mean[j,0])/std[j,0]·v, (y−mean[j,1])/std[j,1]·v, (z−mean[j,2])/std[j,2]·v, v] with v = mask[t,j] ∈ {0,1};
columns 60..63 = root [(x−rootMean)/rootStd·r, …, r] with r = rootMask[t].
"""
import hashlib
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn

MODEL_NAME = "body-action-lstm"
MODEL_VERSION = "1.0.0"
ONNX_OPSET = 17
INPUT_NAME = "input"
OUTPUT_NAME = "logits"
PARITY_MAX_ABS = 1e-4          # float32 LSTM, PyTorch CPU vs ONNX Runtime CPU
VALID_COLUMNS = list(range(3, 60, 4))   # per-joint validity flags inside the 64 features
EXPECTED = {
    "dataset_version": "1.0.0", "num_classes": 17, "T": 30, "model_hz": 15, "source_stride": 2, "frame_features": 64,
    "use_root": True, "body_schema_version": 1, "preprocessing_version": 1,
}
EXPECTED_LSTM = {"input_size": 64, "hidden_size": 128, "num_layers": 2, "num_classes": 17, "bidirectional": False}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_lstm_checkpoint(ck, classes, body_joints):
    """Raise ValueError listing every mismatch between a best_lstm.pth dict and the frozen Body Actions V1 contract."""
    problems = []
    if ck.get("format") != "body-action-checkpoint" or ck.get("format_version") != 2:
        problems.append(f"format {ck.get('format')} v{ck.get('format_version')}")
    if ck.get("model_type") != "lstm":
        problems.append(f"model_type {ck.get('model_type')} ≠ lstm")
    d = ck.get("data", {})
    for k, v in EXPECTED.items():
        if d.get(k) != v:
            problems.append(f"data.{k} = {d.get(k)!r} ≠ {v!r}")
    if d.get("classes") != classes:
        problems.append("class mapping differs from the dataset's actions.json")
    if d.get("body_joints") != body_joints:
        problems.append("body joint order differs")
    cfg = ck.get("model_config", {})
    for k, v in EXPECTED_LSTM.items():
        if cfg.get(k) != v:
            problems.append(f"model_config.{k} = {cfg.get(k)!r} ≠ {v!r}")
    st = ck.get("feature_stats", {})
    shapes = {"joint_mean": (15, 3), "joint_std": (15, 3), "root_mean": (3,), "root_std": (3,)}
    for k, shp in shapes.items():
        t = st.get(k)
        if t is None or tuple(t.shape) != shp or not torch.isfinite(t).all():
            problems.append(f"feature_stats.{k} missing / wrong shape / non-finite")
    if all(st.get(k) is not None for k in ("joint_std", "root_std")) and not ((st["joint_std"] > 0).all() and (st["root_std"] > 0).all()):
        problems.append("feature_stats std must be > 0")
    if "best_validation" not in ck or "state_dict" not in ck:
        problems.append("missing best_validation / state_dict")
    if problems:
        raise ValueError("checkpoint incompatible with Body Actions V1 LSTM export:\n  - " + "\n  - ".join(problems))


def standardized_frame_features(positions, mask, root, root_mask, stats):
    """NumPy reference of the model input (what the browser must reproduce). Shapes [T,15,3], [T,15], [T,3], [T] → [T,64]."""
    pos = (np.asarray(positions, np.float32) - stats["joint_mean"]) / stats["joint_std"]
    rt = (np.asarray(root, np.float32) - stats["root_mean"]) / stats["root_std"]
    m = np.asarray(mask, np.float32)[..., None]
    rm = np.asarray(root_mask, np.float32)[..., None]
    T = pos.shape[0]
    joints = np.concatenate([pos * m, m], axis=-1).reshape(T, 60)
    return np.concatenate([joints, rt * rm, rm], axis=-1).astype(np.float32)


class OnnxLSTMExport(nn.Module):
    """Single-input wrapper: frame validity = any raw joint-valid flag set (identical to training's frame_validity)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features):
        frame_valid = features[:, :, 3:60:4].sum(dim=-1) > 0
        return self.model(features, frame_valid)


def export_onnx(model, path, opset=ONNX_OPSET):
    wrapper = OnnxLSTMExport(copy_to_cpu_eval(model))
    dummy = torch.zeros(2, EXPECTED["T"], EXPECTED["frame_features"])
    dummy[:, :, VALID_COLUMNS] = 1.0
    torch.onnx.export(wrapper, (dummy,), path, input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                      dynamic_axes={INPUT_NAME: {0: "B"}, OUTPUT_NAME: {0: "B"}}, opset_version=opset,
                      do_constant_folding=True, dynamo=False)
    return path


def copy_to_cpu_eval(model):
    import copy
    return copy.deepcopy(model).to("cpu").eval()


def check_onnx(path):
    """onnx.checker + the I/O contract (names, dtypes, dims). Returns a JSON-safe description."""
    import onnx
    m = onnx.load(path)
    onnx.checker.check_model(m, full_check=True)

    def describe(v):
        dims = [d.dim_param if d.dim_param else d.dim_value for d in v.type.tensor_type.shape.dim]
        return {"name": v.name, "dtype": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type).lower(), "shape": dims}

    inputs = [describe(v) for v in m.graph.input]
    outputs = [describe(v) for v in m.graph.output]
    want_in = {"name": INPUT_NAME, "dtype": "float", "shape": ["B", EXPECTED["T"], EXPECTED["frame_features"]]}
    want_out = {"name": OUTPUT_NAME, "dtype": "float", "shape": ["B", EXPECTED["num_classes"]]}
    if inputs != [want_in] or outputs != [want_out]:
        raise ValueError(f"ONNX I/O contract mismatch: inputs {inputs}, outputs {outputs}")
    opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    return {"inputs": inputs, "outputs": outputs, "opset": int(opset), "ops": sorted({n.op_type for n in m.graph.node})}


def check_parity(model, onnx_path, features, real_count, max_abs=PARITY_MAX_ABS):
    """PyTorch (checkpoint model, CPU) vs ONNX Runtime CPU on the same [N,30,64]; also batch-1 runs (dynamic B).

    The first `real_count` rows are real validation windows (argmax must match there). Raises on any failure."""
    import onnxruntime as ort
    x = np.ascontiguousarray(features, dtype=np.float32)
    ref_model = OnnxLSTMExport(copy_to_cpu_eval(model))
    with torch.no_grad():
        ref = ref_model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    got = sess.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
    single = np.concatenate([sess.run([OUTPUT_NAME], {INPUT_NAME: x[i:i + 1]})[0] for i in range(len(x))])
    diff = np.abs(got - ref)
    diff1 = np.abs(single - ref)
    argmax_equal = bool((got.argmax(1)[:real_count] == ref.argmax(1)[:real_count]).all()
                        and (single.argmax(1)[:real_count] == ref.argmax(1)[:real_count]).all())
    report = {"samples": int(len(x)), "real_samples": int(real_count), "max_abs_diff": float(max(diff.max(), diff1.max())),
              "mean_abs_diff": float(diff.mean()), "argmax_identical": argmax_equal, "tolerance_max_abs": max_abs,
              "batch_sizes_tested": [int(len(x)), 1], "reference": "PyTorch CPU (checkpoint weights) vs ONNX Runtime CPU"}
    if not (np.isfinite(got).all() and report["max_abs_diff"] <= max_abs and argmax_equal):
        raise AssertionError(f"ONNX parity FAILED: {report}")
    return report, ref, got


def json_safe(o):
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, torch.Tensor):
        return json_safe(o.detach().cpu().tolist())
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, (np.floating, float)):
        if not math.isfinite(float(o)):
            raise ValueError("non-finite value in metadata")
        return float(o)
    if isinstance(o, (np.integer, int)) and not isinstance(o, bool):
        return int(o)
    if o is None or isinstance(o, (bool, str)):
        return o
    raise TypeError(f"not JSON-safe: {type(o)}")


def metric_summary(m):
    keep = ("n", "accuracy", "macro_precision", "macro_recall", "macro_f1", "per_class_recall")
    return {k: m[k] for k in keep if k in m}


def build_metadata(ck, onnx_path, onnx_info, parity, checkpoint_ref, checkpoint_sha256, test_metrics=None,
                   test_metrics_source=None):
    d = ck["data"]
    cfg = ck["model_config"]
    classes = d["classes"]
    meta = {
        # --- names aligned with src/perception/compatibility.ts ModelSidecar where they overlap ---
        "modelId": MODEL_NAME, "modelVersion": MODEL_VERSION, "task": "bodyWindow",
        "bodySchemaVersion": d["body_schema_version"], "preprocessingVersion": d["preprocessing_version"],
        "canonicalRateHz": 30, "modelStride": d["source_stride"], "windowLength": d["T"],
        "windowDurationMs": d["T"] * d["source_stride"] * 1000 // 30, "bodyJointOrder": d["body_joints"],
        "inputs": {INPUT_NAME: {"shape": ["B", d["T"], d["frame_features"]], "dtype": "float32"}},
        "outputs": {OUTPUT_NAME: {"shape": ["B", d["num_classes"]], "dtype": "float32", "meaning": "raw logits (apply softmax)"}},
        "outputLabels": [c["name"] for c in classes],
        "onnxOpset": onnx_info["opset"], "modelHash": "sha256:" + sha256_file(onnx_path),
        # --- Body Actions specifics ---
        "architecture": {"type": "LSTM", "input_size": cfg["input_size"], "hidden_size": cfg["hidden_size"],
                         "num_layers": cfg["num_layers"], "bidirectional": cfg["bidirectional"], "dropout_train_only": cfg["dropout"],
                         "summary": "per-timestep frame features → 2-layer LSTM → top-layer output at the last valid timestep → Linear → logits",
                         "frameValidityInGraph": "timestep valid ⇔ any joint-valid column (3, 7, …, 59) > 0"},
        "dataset": {"name": d["dataset"], "version": d["dataset_version"], "artifactSha256": d.get("artifact_sha256")},
        "classes": [{"index": c["index"], "ntuAction": c["ntuAction"], "ntuCode": c["ntuCode"], "name": c["name"]} for c in classes],
        "numClasses": d["num_classes"], "T": d["T"], "modelRateHz": d["model_hz"], "historySeconds": d["T"] / d["model_hz"],
        "featureCount": d["frame_features"], "useRoot": d["use_root"],
        "inputEncoding": {
            "name": "bodyActionsFrameFeaturesV1",
            "layout": d["feature_layout"],
            "rawValidColumns": VALID_COLUMNS + [63],
            "frameValidityColumns": VALID_COLUMNS,
            "standardization": {
                "appliedBy": "consumer, before ONNX (not in the graph)",
                "formula": "coordinate' = (coordinate − mean) / std, then multiplied by its valid flag; valid flags stay raw 0/1",
                "jointMean": ck["feature_stats"]["joint_mean"], "jointStd": ck["feature_stats"]["joint_std"],
                "rootMean": ck["feature_stats"]["root_mean"], "rootStd": ck["feature_stats"]["root_std"],
                "fittedOn": "training draws only",
                "seed": ck["training"]["standardization_seed"], "samples": ck["training"]["standardization_samples"],
            },
            "source": "Preprocessing V1 body window {length: T, stride: modelStride} → positions [T,15,3], mask [T,15], root [T,3], rootMask [T]",
        },
        "checkpoint": {"path": checkpoint_ref, "sha256": checkpoint_sha256, "bestEpoch": ck["best_epoch"],
                       "selection": ck["training"]["selection"]},
        "metrics": {
            "validation": {"window": metric_summary(ck["best_validation"]["window"]),
                           "recording": metric_summary(ck["best_validation"]["recording"])},
            "test": ({"window": metric_summary(test_metrics["window"]), "recording": metric_summary(test_metrics["recording"]),
                      "source": test_metrics_source} if test_metrics else None),
        },
        "onnx": {"file": onnx_path.replace("\\", "/").split("/")[-1], "bytes": os.path.getsize(onnx_path),
                 "opset": onnx_info["opset"], "ops": onnx_info["ops"], "dynamicBatch": True},
        "parity": parity,
        "trainingMetadata": {k: ck["training"][k] for k in ("epochs", "batch_size", "learning_rate", "weight_decay", "grad_clip_norm",
                                                             "optimizer", "seed", "train_draw_seed", "torch") if k in ck["training"]},
    }
    safe = json_safe(meta)
    json.dumps(safe, allow_nan=False)
    return safe
