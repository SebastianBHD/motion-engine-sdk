"""ONNX export of the Body Actions V1 LSTM (onnx_export.py).

The LSTM class and build_frame_features are executed FROM THE NOTEBOOK'S OWN CELLS, so these tests exercise exactly
the architecture and feature code the checkpoint was trained with. ONNX tests skip when onnx/onnxruntime are absent.
Run: python3 -m unittest discover -s research/body-actions/training
"""
import copy
import importlib.util
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

import body_actions_dataset as bad
import onnx_export as ox

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")
NOTEBOOK = os.path.join(ROOT, "research/body-actions/training/body_action_training.ipynb")
HAS_ONNX = importlib.util.find_spec("onnx") is not None and importlib.util.find_spec("onnxruntime") is not None


def notebook_cells():
    with open(NOTEBOOK) as fh:
        return ["".join(c["source"]) for c in json.load(fh)["cells"] if c["cell_type"] == "code"]


def notebook_definitions():
    ns = {"torch": torch, "nn": nn}
    for src in notebook_cells():
        if "class LSTMClassifier" in src:
            exec(src[:src.index("\n\n\nwith torch.no_grad")], ns)
        if "def build_frame_features" in src:
            exec(src[:src.index("\n\n\n# Same layout")], ns)
    return ns


NB = notebook_definitions()


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


CLASSES = load_json(os.path.join(ROOT, "research/body-actions/manifests/actions.json"))["classes"]
JOINTS = load_json(os.path.join(ROOT, "research/body-actions/fixtures/body-actions-v1-sample/canonical/export.json"))["jointOrder"]


def fake_stats(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"joint_mean": torch.randn(15, 3, generator=g), "joint_std": torch.rand(15, 3, generator=g) + 0.1,
            "root_mean": torch.randn(3, generator=g), "root_std": torch.rand(3, generator=g) + 0.1}


def make_checkpoint(model):
    """Same dictionary layout as the notebook's save_checkpoint (format v2)."""
    metrics = {"n": 10, "accuracy": 0.5, "macro_precision": 0.5, "macro_recall": 0.5, "macro_f1": 0.5,
               "per_class_recall": [0.5] * 17, "confusion_matrix": [[0] * 17] * 17}
    return {
        "format": "body-action-checkpoint", "format_version": 2, "model_type": "lstm",
        "model_config": {"input_size": 64, "hidden_size": 128, "num_layers": 2, "num_classes": 17, "dropout": 0.2, "bidirectional": False},
        "state_dict": model.state_dict(),
        "data": {"dataset": "body-actions", "dataset_version": "1.0.0", "artifact_sha256": "a" * 64, "classes": CLASSES,
                 "num_classes": 17, "T": 30, "model_hz": 15, "source_stride": 2, "frame_features": 64, "use_root": True,
                 "body_joints": JOINTS, "feature_layout": "per CanonicalBody joint [x, y, z, valid] × 15, then root [x, y, z, valid]",
                 "body_schema_version": 1, "preprocessing_version": 1},
        "feature_stats": fake_stats(), "best_epoch": 7, "best_validation": {"window": metrics, "recording": metrics, "loss": 1.0},
        "training": {"epochs": 40, "batch_size": 64, "learning_rate": 1e-3, "weight_decay": 1e-4, "grad_clip_norm": 1.0,
                     "optimizer": "AdamW", "seed": 42, "train_draw_seed": 2026, "standardization_seed": 1234,
                     "standardization_samples": 20000, "selection": "validation window-level macro-F1", "torch": "2.8.0"},
        "history": {"val_macro_f1": [0.5]},
    }


def model():
    torch.manual_seed(0)
    return NB["LSTMClassifier"](64, 128, 2, 17, 0.2, False).eval()


class NotebookEmbedding(unittest.TestCase):
    def test_notebook_embeds_the_module_verbatim(self):
        cell = next(c for c in notebook_cells() if c.startswith("%%writefile onnx_export.py\n"))
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "onnx_export.py")) as fh:
            self.assertEqual(cell[len("%%writefile onnx_export.py\n"):].rstrip("\n"), fh.read().rstrip("\n"))  # cells drop the final newline

    def test_default_mode_is_export_and_never_trains(self):
        cfg = next(c for c in notebook_cells() if "\nMODE = " in c or c.startswith("# ---- Mode"))
        self.assertIn('MODE = "export"', cfg)
        self.assertIn("RUN_MLP_TRAINING = TRAINS", cfg)
        self.assertIn('RUN_FINAL_TEST = False', cfg)
        self.assertIn('EXPERIMENT_DIR = "/content/drive/MyDrive/puppet-ai/experiments/body-actions-v1/20260930-024201-baseline"', cfg)


class CheckpointCompatibility(unittest.TestCase):
    def test_valid_checkpoint_passes(self):
        ox.validate_lstm_checkpoint(make_checkpoint(model()), CLASSES, JOINTS)

    def test_every_contract_field_is_enforced(self):
        mutations = {
            "dataset version": lambda c: c["data"].__setitem__("dataset_version", "1.0.1"),
            "body schema": lambda c: c["data"].__setitem__("body_schema_version", 2),
            "preprocessing": lambda c: c["data"].__setitem__("preprocessing_version", 2),
            "T": lambda c: c["data"].__setitem__("T", 60),
            "features": lambda c: c["data"].__setitem__("frame_features", 60),
            "rate": lambda c: c["data"].__setitem__("model_hz", 30),
            "use_root": lambda c: c["data"].__setitem__("use_root", False),
            "classes": lambda c: c["data"].__setitem__("classes", list(reversed(CLASSES))),
            "joints": lambda c: c["data"].__setitem__("body_joints", list(reversed(JOINTS))),
            "hidden": lambda c: c["model_config"].__setitem__("hidden_size", 64),
            "layers": lambda c: c["model_config"].__setitem__("num_layers", 1),
            "num classes": lambda c: c["model_config"].__setitem__("num_classes", 20),
            "model type": lambda c: c.__setitem__("model_type", "mlp"),
            "format": lambda c: c.__setitem__("format_version", 1),
            "stats shape": lambda c: c["feature_stats"].__setitem__("joint_mean", torch.zeros(15, 2)),
            "stats nan": lambda c: c["feature_stats"]["root_std"].__setitem__(0, float("nan")),
            "stats zero std": lambda c: c["feature_stats"]["joint_std"].__setitem__((0, 0), 0.0),
        }
        for name, mutate in mutations.items():
            ck = make_checkpoint(model())
            ck = {**ck, "data": copy.deepcopy(ck["data"]), "model_config": dict(ck["model_config"]),
                  "feature_stats": {k: v.clone() for k, v in ck["feature_stats"].items()}}
            mutate(ck)
            with self.subTest(name), self.assertRaises(ValueError):
                ox.validate_lstm_checkpoint(ck, CLASSES, JOINTS)


class FeatureContract(unittest.TestCase):
    """The browser reproduces standardized_frame_features; it must equal the training features bit for bit."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        shutil.copytree(os.path.join(ROOT, "research/body-actions/manifests"), os.path.join(cls.tmp, "manifests"))
        shutil.copytree(os.path.join(ROOT, "research/body-actions/fixtures/body-actions-v1-sample/canonical"), os.path.join(cls.tmp, "canonical"))
        cls.ds = bad.BodyActionsV1(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_reference_equals_notebook_features_bit_for_bit(self):
        stats = fake_stats(3)
        np_stats = {k: v.numpy() for k, v in stats.items()}
        items = self.ds.eval_items("train") + self.ds.eval_items("validation")
        self.assertTrue(any(p[0] is None for _, p in items), "need windows with missing timesteps")
        for rid, plan in items:
            s = self.ds.make_sample(rid, plan)
            t = {k: torch.from_numpy(s[k]).unsqueeze(0) for k in ("positions", "mask", "root", "rootMask")}
            ref = NB["build_frame_features"](t["positions"], t["mask"], t["root"], t["rootMask"], True, stats)[0].numpy()
            mine = ox.standardized_frame_features(s["positions"], s["mask"], s["root"], s["rootMask"], np_stats)
            self.assertTrue(np.array_equal(ref.view(np.uint32), mine.view(np.uint32)), rid)
            self.assertEqual(mine.shape, (30, 64))
            self.assertTrue(set(np.unique(mine[:, ox.VALID_COLUMNS + [63]])) <= {0.0, 1.0}, "valid flags must stay raw 0/1")
            missing = s["mask"] == 0
            self.assertTrue(np.all(mine[:, :60].reshape(30, 15, 4)[missing][:, :3] == 0), "missing joints must stay 0")


@unittest.skipUnless(HAS_ONNX, "onnx / onnxruntime not installed")
class OnnxContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.model = model()
        cls.path = ox.export_onnx(cls.model, os.path.join(cls.tmp, "m.onnx"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_io_contract_and_opset(self):
        info = ox.check_onnx(self.path)
        self.assertEqual(info["inputs"], [{"name": "input", "dtype": "float", "shape": ["B", 30, 64]}])
        self.assertEqual(info["outputs"], [{"name": "logits", "dtype": "float", "shape": ["B", 17]}])
        self.assertEqual(info["opset"], 17)
        self.assertIn("LSTM", info["ops"])
        self.assertNotIn("Softmax", info["ops"])

    def test_parity_including_missing_timesteps_and_dynamic_batch(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((10, 30, 64)).astype(np.float32)
        x[:, :, ox.VALID_COLUMNS + [63]] = 1.0
        x[0, :12] = 0.0          # leading missing timesteps
        x[1, 18:] = 0.0          # trailing missing timesteps
        x[2] = 0.0               # fully missing window
        report, ref, got = ox.check_parity(self.model, self.path, x, real_count=10)
        self.assertLessEqual(report["max_abs_diff"], ox.PARITY_MAX_ABS)
        self.assertTrue(report["argmax_identical"])
        self.assertEqual(report["batch_sizes_tested"], [10, 1])

    def test_parity_failure_is_raised_not_printed(self):
        other = model()
        with torch.no_grad():
            other.classifier.bias.add_(1.0)
        with self.assertRaises(AssertionError):
            ox.check_parity(other, self.path, np.zeros((2, 30, 64), np.float32), real_count=2)

    def test_metadata_is_json_safe_and_complete(self):
        ck = make_checkpoint(self.model)
        info = ox.check_onnx(self.path)
        report, _, _ = ox.check_parity(self.model, self.path, np.ones((3, 30, 64), np.float32), real_count=3)
        test_metrics = {"window": ck["best_validation"]["window"], "recording": ck["best_validation"]["recording"]}
        meta = ox.build_metadata(ck, self.path, info, report, "body-actions-v1/run/checkpoints/best_lstm.pth", "b" * 64,
                                 test_metrics, "body-actions-v1/run/metrics/test_lstm.json")
        text = json.dumps(meta, allow_nan=False)
        self.assertEqual(json.loads(text), meta)
        self.assertEqual(meta["modelHash"], "sha256:" + ox.sha256_file(self.path))
        self.assertEqual((meta["T"], meta["featureCount"], meta["numClasses"], meta["modelRateHz"], meta["historySeconds"]), (30, 64, 17, 15, 2.0))
        self.assertEqual(meta["inputs"], {"input": {"shape": ["B", 30, 64], "dtype": "float32"}})
        self.assertEqual(meta["outputLabels"], [c["name"] for c in CLASSES])
        st = meta["inputEncoding"]["standardization"]
        self.assertEqual((len(st["jointMean"]), len(st["jointMean"][0]), len(st["rootStd"])), (15, 3, 3))
        self.assertEqual(st["jointMean"], ck["feature_stats"]["joint_mean"].tolist())
        self.assertEqual(meta["architecture"]["hidden_size"], 128)
        self.assertEqual(meta["checkpoint"]["bestEpoch"], 7)
        self.assertNotIn("confusion_matrix", json.dumps(meta["metrics"]))
        self.assertIsNone(ox.build_metadata(ck, self.path, info, report, "x", "y")["metrics"]["test"])  # never fabricated
        with self.assertRaises(ValueError):
            ox.json_safe({"x": float("nan")})


if __name__ == "__main__":
    unittest.main()
