"""Browser Body diagnostic recordings ⇄ frozen Python preprocessing / encoder / ONNX.

The committed fixtures (tests/fixtures/body-actions/recordings, made by the TS runtime + recorder + production graph from
synthetic streams) must reproduce exactly offline: tensor hash bit-identical, logits within the CPU/WASM tolerance,
motion diagnostics equal. Run: python3 -m unittest discover -s research/body-actions/training
"""
import io
import os
import unittest
from contextlib import redirect_stdout

import numpy as np

import analyze_body_recordings as an
import body_recording as br

FIXTURES = [os.path.join(br.ROOT, "tests/fixtures/body-actions/recordings", f"{label}.json") for label in ("idle_standing", "idle_partial_body", "wave")]


class BodyRecordingReproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = br.Model()

    def test_fnv1a_matches_typescript_definition(self):
        self.assertEqual(br.fnv1a_float32(np.zeros(0, np.float32)), "811c9dc5")
        self.assertNotEqual(br.fnv1a_float32(np.float32([0.0])), br.fnv1a_float32(np.float32([-0.0])))  # signed zero matters

    def test_recorded_windows_reproduce_hash_logits_and_motion(self):
        for path in FIXTURES:
            rec = br.load_recording(path)
            rows, check, worst, problems = an.collect(rec, os.path.basename(path), self.model)
            self.assertEqual(problems, [], path)
            self.assertGreater(check["hashChecked"], 10)
            self.assertEqual(check.get("hashMismatch", 0), 0)
            self.assertEqual(check.get("logitsChecked", 0), sum(w["status"] == "inferred" for w in rec["windows"]))
            self.assertLessEqual(worst["logits"], an.LOGIT_TOL)
            self.assertLessEqual(worst["motion"], an.MOTION_TOL)

    def test_all_windows_mode_contains_the_live_windows_with_identical_tensors(self):
        rec = br.load_recording(FIXTURES[0])
        s = rec["sessions"][0]
        frames = br.expand_frames(s)
        ends = br.all_window_ends(s)
        live = {w["id"]["endGridIndex"]: w for w in rec["windows"] if w["tensorHash"]}
        self.assertTrue(set(live) <= set(ends))
        for end in ends:
            win, cutoff = br.build_causal_window(frames, s["anchorMs"], end)
            if end in live:
                self.assertEqual(cutoff, live[end]["cutoffMs"])
                self.assertEqual(br.fnv1a_float32(br.encode(win)), live[end]["tensorHash"])

    def test_analysis_report_runs_on_labelled_recordings(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = an.main(FIXTURES + ["--all-windows", "--mask-probe", "--json", os.devnull])
        text = out.getvalue()
        self.assertEqual(code, 0, text)
        for needle in ("idle_standing", "idle_partial_body", "wave", "gate (live)", "blocked body_not_ready", "RAW top-1 distribution", "mean staggering probability", "OPEN-SET VIEW",
                       "AUROC", "lowerBodyMaskFlips", "mask probe"):
            self.assertIn(needle, text)

    def test_legacy_v2_recording_with_capture_mode_is_still_analyzable(self):
        rec = br.load_recording(FIXTURES[1])
        rec["version"] = 2
        rec["captureMode"] = rec.pop("trackingMode")
        rec["captureModeChanges"] = rec.pop("trackingModeChanges")
        for w in rec["windows"]:
            w["gate"]["captureMode"] = w["gate"].pop("trackingMode")
        rows, check, _, problems = an.collect(rec, "legacy-v2", self.model)
        self.assertEqual(problems, [])
        self.assertGreater(check["hashChecked"], 10)
        out = io.StringIO()
        with redirect_stdout(out):
            an.report(rows, self.model.labels)
        self.assertIn("mode fullBody", out.getvalue())

    def test_tampered_recording_is_reported(self):
        rec = br.load_recording(FIXTURES[2])
        w = next(w for w in rec["windows"] if w["status"] == "inferred")
        w["tensorHash"] = "00000000"
        _, check, _, problems = an.collect(rec, "tampered", self.model)
        self.assertEqual(check["hashMismatch"], 1)
        self.assertEqual(len(problems), 1)


if __name__ == "__main__":
    unittest.main()
