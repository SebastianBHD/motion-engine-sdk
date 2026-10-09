"""Unit tests of the Hand Gestures V1 static MLP pipeline (no real training; tiny synthetic data + the committed
mini artifact research/hand-gestures/fixtures/hand-gestures-v1-mini). Run: python3 -m unittest discover -s research/hand-gestures/training
"""
import json
import os
import re
import shutil
import tempfile
import unittest

import numpy as np
import torch

import hand_mlp_augment as aug
import hand_mlp_contract as C
import hand_mlp_metrics as M
import hand_mlp_normalization as N
import hand_mlp_train as T
from hand_mlp_model import CANDIDATES, HandGestureInference, build_model, parameter_count

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..", "..")
MINI = os.path.join(HERE, "..", "fixtures", "hand-gestures-v1-mini")
AUG_FIXTURE = os.path.join(REPO, "tests/fixtures/hand-r1-features-v1/augmentation-parity.json")
TS_CONTRACT = os.path.join(REPO, "src/perception/handGestures/model/contract.ts")


def synthetic(n=400, seed=0):
    """Rows shaped like real F: all have slot A; ~25 % are two-hand rows (slot B + pair)."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, C.FEATURE_SIZE), np.float32)
    X[:, 0:40] = rng.normal(0.3, 0.8, (n, 40))
    o = rng.normal(size=(n, 2))
    X[:, 40:42] = o / np.linalg.norm(o, axis=1, keepdims=True)
    X[:, C.MASK_A] = 1
    two = rng.random(n) < 0.25
    X[two, 43:83] = rng.normal(-0.2, 0.5, (two.sum(), 40))
    ob = rng.normal(size=(two.sum(), 2))
    X[two, 83:85] = ob / np.linalg.norm(ob, axis=1, keepdims=True)
    X[two, C.MASK_B] = 1
    X[two, 86:91] = rng.normal(1.0, 1.5, (two.sum(), 5))
    X[two, C.MASK_PAIR] = 1
    X[:, 16] = 0.0                                               # a constant column (like middleMcp local x)
    y = np.where(two, rng.integers(14, 17, n), rng.integers(0, 14, n)).astype(np.int64)
    return X, y, two


class Contract(unittest.TestCase):
    def test_python_classes_match_typescript_contract_and_artifact(self):
        ts = re.findall(r'\{ id: (\d+), name: "([a-z_]+)"', open(TS_CONTRACT).read())
        self.assertEqual([n for _, n in ts], list(C.CLASS_NAMES))
        self.assertEqual([int(i) for i, _ in ts], list(range(17)))
        self.assertTrue(C.check_artifact_contract(json.load(open(os.path.join(MINI, "artifact.json")))))
        self.assertEqual(C.ONE_HAND_IDS + C.TWO_HAND_IDS, tuple(range(17)))
        self.assertEqual([C.CLASS_NAMES[i] for i in C.TWO_HAND_IDS], ["hand_heart", "take_picture", "timeout"])

    def test_contract_mismatch_is_detected(self):
        art = json.load(open(os.path.join(MINI, "artifact.json")))
        art["policy"]["classes"][1]["name"] = "thumbs"
        with self.assertRaises(ValueError):
            C.check_artifact_contract(art)


class Normalization(unittest.TestCase):
    def test_masks_untouched_absent_groups_zero_and_train_only_statistics(self):
        X, _, two = synthetic()
        stats = N.fit_normalization(X)
        Z = N.apply_normalization_np(X, stats)
        np.testing.assert_array_equal(Z[:, list(C.MASK_COLUMNS)], X[:, list(C.MASK_COLUMNS)])
        self.assertTrue((Z[~two, 43:91] == 0).all())                 # absent slot B / pair stay exactly 0
        np.testing.assert_allclose(np.asarray(stats["mean"])[43:83], X[two, 43:83].mean(axis=0), rtol=1e-5, atol=1e-6)
        self.assertEqual(stats["std"][16], 1.0)                       # constant column: std floor → 1
        self.assertTrue((Z[:, 16] == 0).all())
        self.assertTrue(np.isfinite(Z).all())
        self.assertLess(abs(Z[:, 0:40].mean()), 1e-4)
        self.assertEqual(stats["fittedOn"], "train")

    def test_torch_module_matches_numpy(self):
        X, _, _ = synthetic(200, 1)
        stats = N.fit_normalization(X)
        got = N.MaskedStandardize(stats)(torch.from_numpy(X)).numpy()
        np.testing.assert_allclose(got, N.apply_normalization_np(X, stats), atol=1e-6)


class Model(unittest.TestCase):
    def test_candidate_shapes(self):
        X, _, _ = synthetic(32)
        stats = N.fit_normalization(X)
        sizes = {}
        for name, cfg in CANDIDATES.items():
            m = HandGestureInference(build_model(cfg), stats).eval()
            self.assertEqual(tuple(m(torch.from_numpy(X)).shape), (32, 17))
            sizes[name] = parameter_count(m.mlp)
        self.assertLess(sizes["small"], sizes["medium"])
        self.assertLess(sizes["medium"], sizes["large"])

    def test_class_weights_bounded_and_mean_one(self):
        y = np.concatenate([np.full(1000, c) for c in range(16)] + [np.full(150, 16)]).astype(np.int64)
        w = T.class_weights(y, {"class_weights": "sqrt_inverse_frequency", "clip": [0.5, 3.0]})
        counts = np.bincount(y, minlength=17)
        self.assertAlmostEqual(float((w * counts).sum() / counts.sum()), 1.0, places=9)
        self.assertGreater(w[16], w[0])
        self.assertLessEqual(w.max() / w.min(), 6.0)
        self.assertIsNone(T.class_weights(y, {"class_weights": "none"}))


class Metrics(unittest.TestCase):
    def test_known_confusion(self):
        y = np.array([0, 0, 0, 1, 1, 2, 14, 15])
        p = np.array([0, 1, 0, 1, 0, 2, 15, 15])
        r = M.classification_report(y, p)
        self.assertAlmostEqual(r["accuracy"], 5 / 8)
        self.assertAlmostEqual(r["perClass"]["no_gesture"]["precision"], 2 / 3)
        self.assertAlmostEqual(r["perClass"]["no_gesture"]["recall"], 2 / 3)
        self.assertEqual(r["perClass"]["timeout"]["support"], 0)
        present = ["no_gesture", "like", "dislike", "hand_heart", "take_picture"]           # absent classes excluded
        self.assertAlmostEqual(r["macroF1"], np.mean([r["perClass"][c]["f1"] for c in present]))
        self.assertEqual(r["noGesture"]["falsePositives"], 1)
        self.assertEqual(r["noGesture"]["falseNegatives"], 1)
        self.assertEqual(r["noGesture"]["absorbedBy"]["like"], 1)
        self.assertEqual(r["noGesture"]["rejectedAsNoGesture"]["like"], 1)
        hh = next(x for x in r["namedConfusions"] if x["pair"] == ["hand_heart", "take_picture"])
        self.assertEqual(hh["hand_heart->take_picture"], 1)
        self.assertEqual(r["topConfusions"][0]["count"], 1)
        self.assertEqual(np.asarray(r["confusionMatrix"]).sum(), 8)
        self.assertIsNotNone(r["groups"]["twoHand"]["macroF1"])


class Augmentation(unittest.TestCase):
    def test_matches_typescript_production_transforms(self):
        fx = json.load(open(AUG_FIXTURE))
        for c in fx["cases"]:
            base = torch.tensor([c["base"]], dtype=torch.float64)
            np.testing.assert_allclose(aug.mirror_features(base, torch.tensor([True]))[0].numpy(), c["mirrored"], atol=1e-6, err_msg=c["name"])
            for (sx, sy), expected in zip(fx["scales"], c["scaled"]):
                got = aug.scale_features(base, torch.tensor([sx], dtype=torch.float64), torch.tensor([sy], dtype=torch.float64))[0].numpy()
                np.testing.assert_allclose(got, expected, atol=1e-5, err_msg=f"{c['name']} {sx},{sy}")

    def test_invariants(self):
        X, _, two = synthetic(300, 2)
        Xt = torch.from_numpy(X)
        yes = torch.ones(len(X), dtype=torch.bool)
        np.testing.assert_allclose(aug.mirror_features(aug.mirror_features(Xt, yes), yes).numpy(), X, atol=1e-6)
        # identity scaling reproduces GENUINE R1 vectors (random rows are not R1-consistent, so use TS-produced ones)
        real = torch.tensor([c["base"] for c in json.load(open(AUG_FIXTURE))["cases"]], dtype=torch.float32)
        ones = torch.ones(real.shape[0])
        np.testing.assert_allclose(aug.scale_features(real, ones, ones).numpy(), real.numpy(), atol=1e-5)
        g = torch.Generator().manual_seed(0)
        out = aug.augment_batch(Xt, aug.AUGMENTATION_PRESETS["conservative"], g).numpy()
        np.testing.assert_array_equal(out[:, list(C.MASK_COLUMNS)], X[:, list(C.MASK_COLUMNS)])
        self.assertTrue((out[~two, 43:91] == 0).all())                # single-hand rows stay single-hand
        self.assertTrue(np.isfinite(out).all())
        self.assertIs(aug.augment_batch(Xt, aug.AUGMENTATION_PRESETS["none"], g), Xt)


class TrainingAndArtifacts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _tiny_run(self, name="small", augmentation="conservative"):
        data = T.load_train_val(MINI)
        stats = N.fit_normalization(data["train"]["X"])
        cfg = {**T.DEFAULT_TRAIN_CONFIG, "max_epochs": 2, "batch_size": 4, "eval_batch_size": 64}
        cfg["loss"] = {"type": "cross_entropy", "class_weights": "none"}                    # mini train lacks most classes
        res = T.train_candidate(name, CANDIDATES[name], augmentation, data, stats, cfg, torch.device("cpu"), log=lambda *_: None)
        return data, stats, cfg, res

    def test_tiny_training_checkpoint_roundtrip(self):
        data, stats, cfg, res = self._tiny_run()
        self.assertEqual(len(res["history"]), 2)
        self.assertIn("macroF1", res["val"])
        ck = T.checkpoint_dict(res, stats, cfg, T.dataset_identity(MINI), T.environment_info("cpu"))
        path = os.path.join(self.tmp, "best.pth")
        torch.save(ck, path)
        model, loaded = T.load_checkpoint(path)
        self.assertEqual(loaded["classes"], list(C.CLASS_NAMES))
        self.assertEqual(loaded["dataset"]["artifact"], "hand-gestures-v1")
        X = data["val"]["X"]
        with torch.no_grad():
            np.testing.assert_allclose(model(torch.from_numpy(X)).numpy(), res["model"].eval()(torch.from_numpy(X)).numpy(), atol=1e-6)
        bad = dict(ck, classes=list(reversed(C.CLASS_NAMES)))
        with self.assertRaises(ValueError):
            T.validate_checkpoint(bad)

    def test_selection_freeze_and_single_test_guard(self):
        a = {"name": "small", "params": 10, "val": {"macroF1": 0.80000}}
        b = {"name": "large", "params": 99, "val": {"macroF1": 0.80005}}
        c = {"name": "medium", "params": 50, "val": {"macroF1": 0.70}}
        self.assertEqual(T.select_winner([b, a, c])["name"], "small")             # within 1e-4 → fewer params
        data, stats, cfg, res = self._tiny_run()
        exp = T.new_experiment_dir(self.tmp)
        with self.assertRaises(RuntimeError):
            T.final_test(exp, MINI, "cpu")                                       # nothing frozen yet
        path = os.path.join(exp, "best.pth")
        torch.save(T.checkpoint_dict(res, stats, cfg, T.dataset_identity(MINI), {}), path)
        T.freeze_winner(exp, res, path)
        rep, _, test = T.final_test(exp, MINI, "cpu")
        self.assertEqual(rep["n"], len(test["y"]))
        with self.assertRaises(RuntimeError):
            T.final_test(exp, MINI, "cpu")                                       # only once
        self.assertNotEqual(T.new_experiment_dir(self.tmp), exp)                 # never reuses a non-empty dir

    def test_onnx_contract_and_parity(self):
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnx / onnxruntime not installed")
        import hand_mlp_onnx as O
        data, stats, cfg, res = self._tiny_run("medium", "none")
        path = os.path.join(self.tmp, "best.pth")
        torch.save(T.checkpoint_dict(res, stats, cfg, T.dataset_identity(MINI), {}), path)
        X, y, two = synthetic(64, 3)
        Xp, groups = O.parity_samples(X, y, np.where(two, 2, 1).astype(np.uint8), per_group=20)
        onnx_path, meta = O.export_with_parity(path, os.path.join(self.tmp, "export"), Xp, groups)
        self.assertTrue(meta["parity"]["passed"])
        self.assertTrue(meta["normalizationEmbedded"])
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        for b in (1, 5):
            self.assertEqual(sess.run(["logits"], {"features": X[:b]})[0].shape, (b, 17))
        self.assertEqual(O.check_onnx(onnx_path)["inputs"][0][1], ["B", 92])


class Notebook(unittest.TestCase):
    def test_notebook_embeds_the_current_modules(self):
        nb = json.load(open(os.path.join(HERE, "hand_gesture_mlp_training.ipynb")))
        embedded = {}
        for cell in nb["cells"]:
            src = "".join(cell["source"])
            if cell["cell_type"] == "code" and src.startswith("%%writefile "):
                header, body = src.split("\n", 1)
                embedded[os.path.basename(header.split()[1])] = body
        self.assertGreaterEqual(len(embedded), 8)
        for name, body in embedded.items():
            with open(os.path.join(HERE, name), encoding="utf-8") as fh:
                self.assertEqual(body, fh.read(), f"{name} is stale: run research/hand-gestures/training/build_hand_gesture_mlp_notebook.py")


if __name__ == "__main__":
    unittest.main()
