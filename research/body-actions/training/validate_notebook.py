"""Execute body_action_training.ipynb in FRESH kernels on the local Body Actions V1 artifact (no real training).

  A. MODE="train", shrunk to 1 epoch × 4 batches → a real-format experiment folder (best_lstm.pth with validation
     metrics over all 6,818 windows, and a recorded test_lstm.json whose numbers this script never reads).
  B. MODE="export" in a NEW kernel on that folder (+ RUN_FULL_CHECKPOINT_VALIDATION): must skip every training/test
     stage, run no training epoch, reproduce the stored validation metrics, pass ONNX parity and write
     export/body_action_lstm_v1.onnx + .metadata.json (checked here: SHA-256, contract, ONNX Runtime reload).
  C. MODE="smoke": the pipeline check still works.

Usage: python3 research/body-actions/training/validate_notebook.py [--artifact artifacts/body-actions-v1] [--device cpu] [--save-executed DIR]
Needs: torch numpy matplotlib nbformat nbclient ipykernel onnx onnxruntime
"""
import argparse
import glob
import hashlib
import json
import os
import re
import tempfile

import nbformat
import numpy as np
from nbclient import NotebookClient

NOTEBOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "body_action_training.ipynb")


def patch(nb, values):
    cfg = [c for c in nb.cells if c.cell_type == "code" and re.search(r"^MODE = ", c.source, re.M)]
    assert len(cfg) == 1, "expected exactly one configuration cell"
    for name, value in values.items():
        cfg[0].source, n = re.subn(rf"^{name} = [^#\n]*", f"{name} = {value!r}  ", cfg[0].source, flags=re.M)
        assert n == 1, name


def text(nb):
    out = []
    for c in nb.cells:
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                out.append(o["text"])
    return "\n".join(out)


def run(values, work, save, tag):
    nb = nbformat.read(NOTEBOOK, as_version=4)
    patch(nb, values)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": work}}).execute()
    if save:
        os.makedirs(save, exist_ok=True)
        nbformat.write(nb, os.path.join(save, f"body_action_training.{tag}.ipynb"))
    return text(nb)


def expect(out, markers, absent=()):
    missing = [m for m in markers if m not in out]
    present = [m for m in absent if re.search(m, out)]
    assert not missing and not present, f"missing {missing}, unexpected {present}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="artifacts/body-actions-v1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--save-executed", default=None)
    a = ap.parse_args()
    nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))
    default = nbformat.read(NOTEBOOK, as_version=4)
    assert re.search(r'^MODE = "export"', next(c.source for c in default.cells if "MODE = " in c.source), re.M), "default MODE must be export"
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["BODY_ACTIONS_SOURCE"] = os.path.abspath(a.artifact)
        os.environ["BODY_ACTIONS_LOCAL"] = os.path.join(tmp, "content", "body-actions-v1")
        os.environ["BODY_ACTIONS_EXPERIMENTS"] = os.path.join(tmp, "drive", "experiments", "body-actions-v1")

        out = run({"MODE": "train", "EPOCHS": 1, "TRAIN_SAMPLES_PER_EPOCH": 256, "RUN_FINAL_TEST": True,
                   "DEVICE_PREFERENCE": a.device}, tmp, a.save_executed, "A-train")
        expect(out, ["[RUN]  MLP training", "[RUN]  LSTM training", "→ best mlp", "→ best lstm", "Checkpoint roundtrip OK", "FINAL TEST DONE"])
        exp_dir = sorted(glob.glob(os.path.join(tmp, "drive", "experiments", "body-actions-v1", "*-baseline")))[-1]
        print("A. train mode (1 epoch × 4 batches): experiment folder", os.path.basename(exp_dir))

        os.environ["BODY_ACTIONS_EXPERIMENT_DIR"] = exp_dir
        before = {p: os.path.getmtime(p) for p in glob.glob(os.path.join(exp_dir, "*", "*")) + glob.glob(os.path.join(exp_dir, "*.json"))}
        out = run({"RUN_FULL_CHECKPOINT_VALIDATION": True, "DEVICE_PREFERENCE": a.device}, tmp, a.save_executed, "B-export")
        expect(out, ["[SKIP] MLP training", "[SKIP] LSTM training", "[SKIP] full validation evaluation", "[SKIP] Final test",
                     "[SKIP] standardization computation", "[SKIP] one-step demo", "[RUN]  loaded", "valid local copy found",
                     "[RUN]  full checkpoint validation reproduced the stored metrics", "ONNX PARITY PASSED", "EXPORT COMPLETE"],
               absent=[r"epoch +\d+/\d+ \|", r"→ best "])
        changed = [p for p, t in before.items() if os.path.getmtime(p) != t]
        assert not changed, f"export modified existing experiment files: {changed}"
        onnx_path = os.path.join(exp_dir, "export", "body_action_lstm_v1.onnx")
        meta = json.load(open(os.path.join(exp_dir, "export", "body_action_lstm_v1.metadata.json")))
        assert meta["modelHash"] == "sha256:" + hashlib.sha256(open(onnx_path, "rb").read()).hexdigest()
        assert meta["inputs"] == {"input": {"shape": ["B", 30, 64], "dtype": "float32"}}
        assert meta["outputs"]["logits"]["shape"] == ["B", 17] and meta["onnxOpset"] == 17 and meta["numClasses"] == 17
        assert meta["parity"]["argmax_identical"] and meta["parity"]["max_abs_diff"] <= 1e-4
        assert meta["metrics"]["test"] is not None and meta["metrics"]["test"]["source"].endswith("metrics/test_lstm.json")
        assert not any(s in json.dumps(meta) for s in (tmp, "/Users/", "/content/"))
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        for b in (1, 3):
            y = sess.run(["logits"], {"input": np.zeros((b, 30, 64), np.float32)})[0]
            assert y.shape == (b, 17) and np.isfinite(y).all()
        print(f"B. export mode (fresh kernel, no training): ONNX {os.path.getsize(onnx_path):,} bytes, "
              f"parity max |Δ| {meta['parity']['max_abs_diff']:.1e} on {meta['parity']['samples']} inputs, metadata OK")
        del os.environ["BODY_ACTIONS_EXPERIMENT_DIR"]

        out = run({"MODE": "smoke", "DEVICE_PREFERENCE": a.device}, tmp, a.save_executed, "C-smoke")
        expect(out, ["SMOKE TEST MODE", "→ best mlp", "→ best lstm", "Checkpoint roundtrip OK", "[SKIP] ONNX export"])
        print("C. smoke mode: OK")
    print("OK")


if __name__ == "__main__":
    main()
