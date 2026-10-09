"""Smoke tests of the Hand Gestures V1 reference loader against the committed mini artifact
(research/hand-gestures/fixtures/hand-gestures-v1-mini, produced by research/hand-gestures/dataset/handGesturesV1Dataset.test.ts from synthetic annotations).
Run: python3 -m unittest discover -s research/hand-gestures/training
"""
import os
import shutil
import tempfile
import unittest

import numpy as np

import hand_gestures_v1_dataset as hg

MINI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "hand-gestures-v1-mini")


class MiniArtifact(unittest.TestCase):
    def test_checksums_and_contract(self):
        artifact = hg.verify_checksums(MINI)
        self.assertEqual(artifact["artifact"], "hand-gestures-v1")
        self.assertEqual(artifact["contracts"]["features"]["size"], 92)
        self.assertEqual(len(artifact["policy"]["classes"]), 17)
        self.assertEqual(artifact["policy"]["classes"][14]["hagridSourceClass"], "hand_heart")

    def test_every_split_loads_with_exact_dtypes_and_shapes(self):
        for split in hg.SPLITS:
            ds = hg.load_split(MINI, split, selection=None)
            n = ds.X.shape[0]
            self.assertEqual(ds.X.dtype, np.float32)
            self.assertEqual(ds.X.shape, (n, 92))
            self.assertEqual(ds.y.dtype, np.int64)
            self.assertEqual(ds.y.shape, (n,))
            self.assertEqual(len(ds.sample_ids), n)
            self.assertTrue(np.isfinite(ds.X).all())
            self.assertFalse((ds.X == 0).all(axis=1).any())
            np.testing.assert_array_equal(ds.X[:, 42], np.ones(n, np.float32))  # slot A mask
            np.testing.assert_array_equal(ds.X[:, 91] == 1, ds.hand_count == 2)  # pair mask ⇔ two hands

    def test_train_content_and_selection(self):
        full = hg.load_split(MINI, "train", selection=None)
        names = full.class_names
        self.assertEqual(sorted({names[i] for i in full.y}), ["hand_heart", "like", "no_gesture"])
        self.assertTrue(all(sid.startswith("train/") for sid in full.sample_ids))
        sel = hg.load_split(MINI, "train", selection="default-v1")
        self.assertLessEqual(sel.X.shape[0], full.X.shape[0])
        np.testing.assert_array_equal(sel.X, full.X[sel.rows])
        self.assertEqual(sel.sample_ids, [full.sample_ids[i] for i in sel.rows])

    def test_tampered_artifact_is_rejected(self):
        tmp = tempfile.mkdtemp()
        try:
            dst = os.path.join(tmp, "a")
            shutil.copytree(MINI, dst)
            with open(os.path.join(dst, "report.json"), "a") as fh:
                fh.write(" ")
            with self.assertRaises(ValueError):
                hg.verify_checksums(dst)
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
