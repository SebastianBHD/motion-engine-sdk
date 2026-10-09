"""Execute hand_gesture_mlp_training.ipynb end-to-end in a FRESH kernel on the committed SYNTHETIC mini artifact
(research/hand-gestures/fixtures/hand-gestures-v1-mini) — a pipeline check, never a real training run: 1 epoch, CPU, one capacity,
both augmentation presets, plain cross-entropy (the mini set lacks most classes), output in a temp folder.
Checks: every phase ran in order, winner.json frozen before test_metrics.json, ONNX exported with parity passed.

Usage: python3 research/hand-gestures/training/validate_hand_gesture_notebook.py
Needs: nbformat nbclient ipykernel torch numpy onnx onnxruntime
"""
import json
import os
import re
import tempfile

import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, "hand_gesture_mlp_training.ipynb")
MINI = os.path.abspath(os.path.join(HERE, "..", "fixtures", "hand-gestures-v1-mini"))


def patch(nb, values):
    cfg = [c for c in nb.cells if c.cell_type == "code" and re.search(r"^DATASET_DIR = ", c.source, re.M)]
    assert len(cfg) == 1, "expected exactly one configuration cell"
    for name, value in values.items():
        cfg[0].source, n = re.subn(rf"^{name} = [^#\n]*", f"{name} = {value!r}  ", cfg[0].source, flags=re.M)
        assert n == 1, name


def main():
    work = tempfile.mkdtemp(prefix="hg-nb-")
    out_root = os.path.join(work, "models")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    patch(nb, {"DATASET_DIR": MINI, "OUTPUT_ROOT": out_root, "MAX_EPOCHS": 1, "BATCH_SIZE": 4, "CANDIDATE_NAMES": ["small"],
               "CLASS_WEIGHTS": "none", "DEVICE": "cpu", "COPY_TO_LOCAL": False})
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": work}}).execute()
    exp = os.path.join(out_root, "mlp-v1")
    expected = ["config.json", "val_comparison.json", "best_mlp.pth", "winner.json", "test_metrics.json", "summary.json",
                "candidates/small-none/best.pth", "candidates/small-conservative/best.pth",
                "export/hand_gesture_mlp_v1.onnx", "export/hand_gesture_mlp_v1.metadata.json"]
    missing = [f for f in expected if not os.path.exists(os.path.join(exp, f))]
    assert not missing, f"missing outputs: {missing}"
    winner = json.load(open(os.path.join(exp, "winner.json")))
    assert winner["test_evaluated"] is True and winner["selected_by"] == "val_macro_f1"
    assert os.path.getmtime(os.path.join(exp, "test_metrics.json")) >= os.path.getmtime(os.path.join(exp, "best_mlp.pth"))
    meta = json.load(open(os.path.join(exp, "export/hand_gesture_mlp_v1.metadata.json")))
    assert meta["parity"]["passed"] and meta["normalizationEmbedded"] and meta["input"]["shape"] == ["B", 92]
    text = "\n".join(o.get("text", "") for c in nb.cells for o in c.get("outputs", []) if o.get("output_type") == "stream")
    order = [text.index(s) for s in ("==> small-none", "WINNER:", '"winner"', "TEST (frozen winner)", "max_abs_diff")]
    assert order == sorted(order), "phases did not run in the required order"
    print(f"notebook OK: {exp}\n  winner {winner['winner']}, ONNX parity max |Δ| {meta['parity']['max_abs_diff']:.2e}")


if __name__ == "__main__":
    main()
