"""Hand Gestures V1 static MLP — training, VAL-only model selection, guarded single TEST evaluation.

Chronology enforced by the API (the notebook only orchestrates it):
  PHASE A  load_train_val()              TRAIN + VAL only (TEST is not even loaded)
           train_candidate(...)          gradient updates on TRAIN; every epoch evaluated on VAL
  PHASE B  compare on VAL                (results dicts: VAL metrics of each candidate's best epoch)
  PHASE C  select_winner(results)        highest VAL macro-F1 (tie within 1e-4 → fewer parameters)
  PHASE D  freeze_winner(...)            writes winner.json (+ checkpoint sha256); nothing changes after this
  PHASE E  final_test(...)               refuses without winner.json, refuses if test was already evaluated,
                                         loads TEST for the first time, evaluates the frozen checkpoint ONCE
"""
import copy
import datetime
import hashlib
import json
import os
import platform
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import hand_gestures_v1_dataset as hg
from hand_mlp_augment import AUGMENTATION_PRESETS, augment_batch, describe
from hand_mlp_contract import CLASS_NAMES, CLASSES_VERSION, FEATURE_SIZE, NUM_CLASSES, check_artifact_contract
from hand_mlp_metrics import classification_report
from hand_mlp_model import CANDIDATES, HandGestureInference, build_model, parameter_count
from hand_mlp_normalization import fit_normalization

CHECKPOINT_FORMAT = "hand-gesture-mlp-checkpoint"
CHECKPOINT_FORMAT_VERSION = 1
SELECTION = "default-v1"

DEFAULT_TRAIN_CONFIG = {
    "seed": 20261004,
    "batch_size": 1024,
    "eval_batch_size": 16384,
    "max_epochs": 60,
    "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4},
    "scheduler": {"type": "ReduceLROnPlateau", "monitor": "val_macro_f1", "factor": 0.5, "patience": 3, "min_lr": 1e-5},
    "early_stopping": {"monitor": "val_macro_f1", "patience": 8, "min_delta": 1e-4},
    "loss": {"type": "cross_entropy", "class_weights": "sqrt_inverse_frequency", "clip": [0.5, 3.0]},
    "selection_metric": "val_macro_f1",
}


# ------------------------------------------------------------------------------------------------ environment

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def environment_info(device):
    info = {"python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
            "device": str(device), "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "determinism": "seeded (Python/NumPy/PyTorch/CUDA); CPU runs repeat exactly, GPU runs may differ in the last bits (non-deterministic cuBLAS/atomics not forced off)"}
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def select_device(preference="auto"):
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


# ------------------------------------------------------------------------------------------------------- data

def dataset_identity(dataset_dir):
    with open(os.path.join(dataset_dir, "artifact.json"), "rb") as fh:
        raw = fh.read()
    artifact = json.loads(raw)
    check_artifact_contract(artifact)
    return {"artifact": artifact["artifact"], "datasetVersion": artifact["datasetVersion"], "exporterVersion": artifact["exporterVersion"],
            "contracts": {k: v for k, v in artifact["contracts"].items() if k.endswith("Version")}, "selection": SELECTION,
            "artifactJsonSha256": hashlib.sha256(raw).hexdigest(), "totals": artifact.get("totals")}


def _load(dataset_dir, split):
    ds = hg.load_split(dataset_dir, split, selection=SELECTION)
    if ds.X.dtype != np.float32 or ds.X.shape[1] != FEATURE_SIZE or ds.y.dtype != np.int64:
        raise ValueError(f"{split}: unexpected dtype/shape")
    if ds.y.min() < 0 or ds.y.max() >= NUM_CLASSES:
        raise ValueError(f"{split}: labels outside 0..{NUM_CLASSES - 1}")
    return {"X": ds.X, "y": ds.y, "sample_ids": ds.sample_ids, "provenance": ds.provenance, "hand_count": ds.hand_count}


def load_train_val(dataset_dir):
    """PHASE A data: TRAIN and VAL only. TEST is loaded exclusively by final_test()."""
    return {"train": _load(dataset_dir, "train"), "val": _load(dataset_dir, "val")}


def class_counts(y):
    return np.bincount(y, minlength=NUM_CLASSES)


def class_weights(y_train, loss_cfg):
    """None (plain CE) or bounded sqrt-inverse-frequency weights from TRAIN counts:
    w_c = sqrt(N / (K · n_c)), clipped to [lo, hi], then rescaled so the TRAIN-sample-weighted mean weight is 1."""
    if loss_cfg.get("class_weights") in (None, "none"):
        return None
    counts = class_counts(y_train).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("a class has no training rows")
    w = np.sqrt(counts.sum() / (NUM_CLASSES * counts))
    lo, hi = loss_cfg.get("clip", [0.5, 3.0])
    w = np.clip(w, lo, hi)
    w = w / ((w * counts).sum() / counts.sum())
    return w


# --------------------------------------------------------------------------------------------------- training

def _batches(n, batch_size, generator=None, device="cpu"):
    order = torch.randperm(n, generator=generator, device=device) if generator is not None else torch.arange(n, device=device)
    for i in range(0, n, batch_size):
        yield order[i:i + batch_size]


@torch.no_grad()
def predict_logits(model, X, batch_size, device):
    model.eval()
    Xt = torch.as_tensor(X, device=device)
    out = [model(Xt[i:i + batch_size]).float().cpu() for i in range(0, Xt.shape[0], batch_size)]
    return torch.cat(out).numpy() if out else np.zeros((0, NUM_CLASSES), np.float32)


def evaluate(model, X, y, batch_size, device):
    logits = predict_logits(model, X, batch_size, device)
    loss = float(nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y)).item()) if len(y) else None
    rep = classification_report(y, logits.argmax(axis=1))
    rep["loss"] = loss
    return rep, logits


def train_candidate(name, model_config, augmentation, data, stats, cfg, device, log=print):
    """Train one candidate on TRAIN, evaluate every epoch on VAL; keep the best VAL macro-F1 state."""
    set_seed(cfg["seed"])                                                   # same init / order across candidates
    model = HandGestureInference(build_model(model_config), stats).to(device)
    preset = AUGMENTATION_PRESETS[augmentation]
    weights = class_weights(data["train"]["y"], cfg["loss"])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device) if weights is not None else None)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    sc = cfg["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=sc["factor"], patience=sc["patience"], min_lr=sc["min_lr"])
    Xtr = torch.as_tensor(data["train"]["X"], device=device)
    ytr = torch.as_tensor(data["train"]["y"], device=device)
    order_gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    aug_gen = torch.Generator(device=device).manual_seed(cfg["seed"] + 1)
    best = {"macroF1": -1.0, "epoch": -1, "state": None, "report": None}
    history, stale = [], 0
    es = cfg["early_stopping"]
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        t0, loss_sum, correct, n = time.time(), 0.0, 0, 0
        for idx in _batches(Xtr.shape[0], cfg["batch_size"], order_gen, device):
            xb = augment_batch(Xtr[idx], preset, aug_gen)
            yb = ytr[idx]
            logits = model(xb)
            loss = criterion(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * yb.shape[0]
            correct += int((logits.argmax(1) == yb).sum().item())
            n += yb.shape[0]
        val, _ = evaluate(model, data["val"]["X"], data["val"]["y"], cfg["eval_batch_size"], device)
        scheduler.step(val["macroF1"])
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": loss_sum / n, "train_acc": correct / n,
               "val_loss": val["loss"], "val_acc": val["accuracy"], "val_macro_precision": val["macroPrecision"],
               "val_macro_recall": val["macroRecall"], "val_macro_f1": val["macroF1"], "seconds": time.time() - t0}
        history.append(row)
        improved = val["macroF1"] > best["macroF1"] + es["min_delta"]
        if improved:
            best = {"macroF1": val["macroF1"], "epoch": epoch, "state": copy.deepcopy(model.state_dict()), "report": val}
            stale = 0
        else:
            stale += 1
        log(f"[{name}] epoch {epoch:3d} lr {row['lr']:.2e} train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
            f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} macroF1 {row['val_macro_f1']:.4f}{' *' if improved else ''}")
        if stale >= es["patience"]:
            log(f"[{name}] early stop: no VAL macro-F1 gain > {es['min_delta']} for {es['patience']} epochs")
            break
    model.load_state_dict(best["state"])
    return {"name": name, "model_config": dict(model_config), "augmentation": augmentation, "augmentation_preset": describe(preset),
            "params": parameter_count(model.mlp), "best_epoch": best["epoch"], "val": best["report"], "history": history,
            "class_weights": None if weights is None else weights.tolist(), "model": model}


# ------------------------------------------------------------------------------------------------ checkpoints

def checkpoint_dict(result, stats, cfg, dataset, env):
    return {"format": CHECKPOINT_FORMAT, "format_version": CHECKPOINT_FORMAT_VERSION, "name": result["name"],
            "model_config": result["model_config"], "state_dict": {k: v.detach().cpu() for k, v in result["model"].state_dict().items()},
            "normalization": stats, "classes": list(CLASS_NAMES), "classes_version": CLASSES_VERSION, "num_classes": NUM_CLASSES,
            "feature_size": FEATURE_SIZE, "input": "raw F=92 float32 (normalization is part of the model)", "dataset": dataset,
            "training": cfg, "augmentation": result["augmentation"], "augmentation_preset": result["augmentation_preset"],
            "class_weights": result["class_weights"], "best_epoch": result["best_epoch"], "history": result["history"],
            "val": result["val"], "environment": env, "params": result["params"]}


def validate_checkpoint(ck):
    problems = []
    if ck.get("format") != CHECKPOINT_FORMAT or ck.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        problems.append("format")
    if ck.get("classes") != list(CLASS_NAMES) or ck.get("num_classes") != NUM_CLASSES or ck.get("classes_version") != CLASSES_VERSION:
        problems.append("class contract")
    if ck.get("feature_size") != FEATURE_SIZE:
        problems.append("feature size")
    for key in ("model_config", "state_dict", "normalization", "dataset", "training", "val", "history"):
        if key not in ck:
            problems.append(f"missing {key}")
    n = ck.get("normalization", {})
    if len(n.get("mean", [])) != FEATURE_SIZE or len(n.get("std", [])) != FEATURE_SIZE or n.get("fittedOn") != "train":
        problems.append("normalization")
    if problems:
        raise ValueError("invalid checkpoint: " + "; ".join(problems))
    return True


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    validate_checkpoint(ck)
    model = HandGestureInference(build_model(ck["model_config"]), ck["normalization"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def new_experiment_dir(root, name="mlp-v1"):
    """Never overwrites: <root>/<name>, else <name>-2, -3, …"""
    os.makedirs(root, exist_ok=True)
    path, k = os.path.join(root, name), 1
    while os.path.exists(path) and os.listdir(path):
        k += 1
        path = os.path.join(root, f"{name}-{k}")
    os.makedirs(path, exist_ok=True)
    return path


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        fh.write("\n")


# ---------------------------------------------------------------------------------------- selection and test

def select_winner(results):
    """PHASE C: highest VAL macro-F1; results within 1e-4 of the best → the one with fewer parameters."""
    best = max(r["val"]["macroF1"] for r in results)
    close = [r for r in results if r["val"]["macroF1"] >= best - 1e-4]
    return min(close, key=lambda r: (r["params"], r["name"]))


def freeze_winner(exp_dir, winner, checkpoint_path):
    """PHASE D: record the frozen decision BEFORE test exists."""
    record = {"winner": winner["name"], "model_config": winner["model_config"], "augmentation": winner["augmentation"],
              "selected_by": "val_macro_f1", "val_macro_f1": winner["val"]["macroF1"], "best_epoch": winner["best_epoch"],
              "checkpoint": os.path.relpath(checkpoint_path, exp_dir), "checkpoint_sha256": sha256_file(checkpoint_path),
              "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "test_evaluated": False}
    path = os.path.join(exp_dir, "winner.json")
    if os.path.exists(path):
        raise RuntimeError("winner.json already exists: the winner of this experiment is already frozen")
    write_json(path, record)
    return record


def final_test(exp_dir, dataset_dir, device, batch_size=16384):
    """PHASE E: the ONLY function that loads TEST. Exactly once per experiment, for the frozen winner."""
    winner_path = os.path.join(exp_dir, "winner.json")
    test_path = os.path.join(exp_dir, "test_metrics.json")
    if not os.path.exists(winner_path):
        raise RuntimeError("refusing TEST: no frozen winner (winner.json) in this experiment")
    if os.path.exists(test_path):
        raise RuntimeError("refusing TEST: it was already evaluated for this experiment")
    with open(winner_path) as fh:
        winner = json.load(fh)
    ckpt = os.path.join(exp_dir, winner["checkpoint"])
    if sha256_file(ckpt) != winner["checkpoint_sha256"]:
        raise RuntimeError("the frozen checkpoint changed after selection")
    model, _ = load_checkpoint(ckpt, device)
    test = _load(dataset_dir, "test")
    rep, logits = evaluate(model, test["X"], test["y"], batch_size, device)
    rep["evaluated_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    rep["winner"] = winner["winner"]
    write_json(test_path, rep)
    winner["test_evaluated"] = True
    write_json(winner_path, winner)
    return rep, logits, test


def per_provenance_report(y, pred, provenance):
    """Metrics restricted to no_gesture rows of each provenance (dedicated vs secondary) — diagnostic only."""
    out = {}
    for code, name in ((1, "dedicated_no_gesture"), (2, "secondary_no_gesture")):
        m = provenance == code
        if m.any():
            out[name] = {"n": int(m.sum()), "predictedNoGesture": float((pred[m] == 0).mean())}
    return out

