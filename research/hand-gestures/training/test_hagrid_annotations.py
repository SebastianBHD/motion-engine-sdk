"""Tests for the HaGRIDv2 annotation reader / record analysis. Run: python3 -m unittest discover -s research/hand-gestures/training -v

Synthetic records only (fast, no dataset needed). If the real annotations are present, a small read-only smoke test
checks the empirical schema assumptions the audit relies on.
"""
import contextlib
import gc
import io
import json
import math
import os
import tempfile
import tracemalloc
import unittest

import numpy as np

import audit_hagrid as audit
import hagrid_annotations as ha



def hand(cx, cy, size=0.05, flip=False, angle_deg=0.0):
    """Plausible open right hand in MediaPipe order, image axes (y down), centred near (cx, cy)."""
    pts = [(0.0, 0.0)]
    pts += [(-0.25 * k - 0.3, -0.3 * k - 0.2) for k in range(1, 5)]          # thumb
    for f, x in enumerate((-0.3, -0.1, 0.1, 0.3)):                            # index…pinky
        pts += [(x, -1.0 - 0.35 * j) for j in range(4)]
    p = np.asarray(pts, dtype=np.float64)
    if flip:
        p[:, 0] = -p[:, 0]
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    p = p @ rot.T * size
    p = p - p.mean(axis=0) + np.array([cx, cy])
    return p


def box_of(p, pad=0.01):
    lo, hi = p.min(0) - pad, p.max(0) + pad
    return [float(lo[0]), float(lo[1]), float(hi[0] - lo[0]), float(hi[1] - lo[1])]


def record(hands, labels, landmarks=None, united=None, **extra):
    rec = {
        "bboxes": [box_of(h) for h in hands],
        "labels": labels,
        "hand_landmarks": landmarks if landmarks is not None else [h.tolist() for h in hands],
        "united_bbox": None,
        "united_label": None,
        "user_id": "a" * 32,
        "meta": {"age": [30.0], "gender": ["female"], "race": ["White"]},
    }
    if united:
        b = np.array(rec["bboxes"])
        x0, y0 = b[:, 0].min(), b[:, 1].min()
        x1, y1 = (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()
        rec["united_bbox"] = [[x0, y0, x1 - x0, y1 - y0]]
        rec["united_label"] = [united]
    rec.update(extra)
    return rec


class StreamingReader(unittest.TestCase):
    def write(self, obj_text):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(obj_text)
        self.addCleanup(os.remove, path)
        return path

    def test_matches_json_load_for_every_chunk_size(self):
        data = {f"id-{i}": {"labels": ["like", "no_gesture"], "x": [0.1 * i, -1e-7, 12345.678], "s": "a,}{\":b\\"}
                for i in range(40)}
        path = self.write(json.dumps(data, indent=4))
        for chunk in (1, 2, 3, 7, 64, 1 << 20):
            self.assertEqual(dict(ha.iter_records(path, chunk_size=chunk)), data, chunk)

    def test_number_split_across_chunks_is_not_truncated(self):
        path = self.write('{"a": 1234567, "b": 0.000123, "c": -1.5e-7}')
        for chunk in range(1, 16):
            self.assertEqual(dict(ha.iter_records(path, chunk_size=chunk)), {"a": 1234567, "b": 0.000123, "c": -1.5e-7})

    def test_empty_object_and_order(self):
        self.assertEqual(list(ha.iter_records(self.write("  {\n}\n"))), [])
        self.assertEqual([k for k, _ in ha.iter_records(self.write('{"z":1,"a":2}'))], ["z", "a"])

    def test_truncated_and_non_object_inputs_raise(self):
        with self.assertRaises(ValueError):
            list(ha.iter_records(self.write('{"a": {"b": [1, 2'), chunk_size=4))
        with self.assertRaises(ValueError):
            list(ha.iter_records(self.write("[1, 2]")))


class Landmarks(unittest.TestCase):
    def test_statuses(self):
        ok = hand(0.5, 0.5).tolist()
        self.assertEqual(ha.parse_landmarks(ok)[0], "ok")
        self.assertEqual(ha.parse_landmarks(ok)[1].shape, (21, 2))
        self.assertEqual(ha.parse_landmarks([])[0], "empty")
        self.assertEqual(ha.parse_landmarks(None)[0], "notList")
        self.assertEqual(ha.parse_landmarks(ok[:20])[0], "wrongCount")
        self.assertEqual(ha.parse_landmarks([p + [0.0] for p in ok])[0], "wrongDims")  # x, y, z would be wrong
        self.assertEqual(ha.parse_landmarks([["a", 1]] + ok[1:])[0], "nonNumeric")
        self.assertEqual(ha.parse_landmarks([[True, 1]] + ok[1:])[0], "nonNumeric")
        self.assertEqual(ha.parse_landmarks([[float("nan"), 1]] + ok[1:])[0], "nonFinite")

    def test_chirality_flips_with_mirror_and_is_rotation_invariant(self):
        p = hand(0.5, 0.5)
        m = hand(0.5, 0.5, flip=True)
        self.assertEqual(ha.chirality_2d(p), -ha.chirality_2d(m))
        self.assertEqual(ha.chirality_2d(hand(0.5, 0.5, angle_deg=170)), ha.chirality_2d(p))

    def test_palm_frame_matches_runtime_thresholds(self):
        self.assertTrue(ha.palm_frame_2d_ok(hand(0.5, 0.5)))
        edge_on = hand(0.5, 0.5)
        edge_on[:, 0] = 0.5  # palm seen edge-on: all points on one vertical line ⇒ no spread
        self.assertFalse(ha.palm_frame_2d_ok(edge_on))

    def test_upright_ratio_scales_with_aspect(self):
        p = hand(0.5, 0.5)
        p[ha.MIDDLE_MCP, 0] = p[ha.WRIST, 0]                    # palm axis exactly vertical …
        p[ha.PINKY_MCP, 1] = p[ha.INDEX_MCP, 1]                 # … and the MCP line exactly horizontal
        r = ha.upright_palm_log_ratio(p)
        q = p.copy()
        q[:, 0] *= 0.5  # x normalized by a twice-as-wide image
        self.assertAlmostEqual(ha.upright_palm_log_ratio(q) - r, math.log(2), places=9)
        self.assertIsNone(ha.upright_palm_log_ratio(hand(0.5, 0.5, angle_deg=90)))


class Records(unittest.TestCase):
    def test_single_hand_record(self):
        rec = ha.analyze_record("id", record([hand(0.3, 0.5)], ["like"]), "like")
        self.assertEqual(rec.issues, [])
        (h,) = rec.hands
        self.assertEqual((h.association, h.label, h.usable), ("own", "like", True))

    def test_secondary_no_gesture_hand_keeps_its_own_label(self):
        rec = ha.analyze_record("id", record([hand(0.3, 0.5), hand(0.7, 0.5)], ["like", "no_gesture"]), "like")
        self.assertEqual([(h.label, h.usable) for h in rec.hands], [("like", True), ("no_gesture", True)])

    def test_swapped_landmarks_are_reassociated_and_change_the_label(self):
        a, b = hand(0.3, 0.5), hand(0.7, 0.5)
        raw = record([a, b], ["like", "no_gesture"], landmarks=[b.tolist(), a.tolist()])
        rec = ha.analyze_record("id", raw, "like")
        self.assertEqual([h.association for h in rec.hands], ["other", "other"])
        self.assertEqual([h.label for h in rec.hands], ["no_gesture", "like"])

    def test_missing_landmarks(self):
        rec = ha.analyze_record("id", record([hand(0.3, 0.5), hand(0.7, 0.5)], ["holy", "holy"],
                                             landmarks=[hand(0.3, 0.5).tolist(), []], united="holy"), "holy")
        self.assertEqual([h.landmark_status for h in rec.hands], ["ok", "empty"])
        self.assertIsNone(ha.two_hand_pair(rec))
        self.assertIsNone(ha.two_hand_pair_lenient(rec))

    def test_duplicate_landmark_sets_are_not_usable(self):
        a = hand(0.5, 0.5)
        boxes = [box_of(a, 0.0), box_of(a + 0.002, 0.0)]
        raw = record([a, a], ["holy", "holy"], landmarks=[a.tolist(), (a + 0.002).tolist()], united="holy")
        raw["bboxes"] = boxes
        rec = ha.analyze_record("id", raw, "holy")
        self.assertTrue(all(h.duplicate and not h.usable for h in rec.hands))
        self.assertIsNone(ha.two_hand_pair_lenient(rec))

    def test_landmarks_outside_every_box_are_unmatched(self):
        raw = record([hand(0.3, 0.5)], ["like"], landmarks=[hand(0.8, 0.2).tolist()])
        (h,) = ha.analyze_record("id", raw, "like").hands
        self.assertEqual((h.association, h.usable), ("unmatched", False))

    def test_two_hand_pair_is_ordered_by_image_x_not_by_slot(self):
        left_in_image, right_in_image = hand(0.3, 0.5, flip=True), hand(0.6, 0.5)
        raw = record([right_in_image, left_in_image], ["hand_heart", "hand_heart"], united="hand_heart")
        rec = ha.analyze_record("id", raw, "hand_heart")
        a, b = ha.two_hand_pair(rec)
        self.assertEqual((a.slot, b.slot), (1, 0))
        rel = ha.pair_relations(a, b)
        self.assertGreater(rel["wristDx"], 0)
        self.assertEqual(rel["chiralityProduct"], -1)
        self.assertAlmostEqual(rel["scaleRatio"], 1.0)

    def test_united_bbox_is_checked_against_union(self):
        raw = record([hand(0.3, 0.5), hand(0.6, 0.5)], ["timeout", "timeout"], united="timeout")
        self.assertAlmostEqual(ha.analyze_record("id", raw, "timeout").united_bbox_union_error, 0.0)
        raw["united_bbox"] = [[0.0, 0.0, 1.0, 1.0]]
        self.assertGreater(ha.analyze_record("id", raw, "timeout").united_bbox_union_error, 0.1)

    def test_schema_issues(self):
        raw = record([hand(0.3, 0.5)], ["like"])
        raw["labels"] = []
        raw["extra"] = 1
        issues = ha.analyze_record("id", raw, "like").issues
        self.assertIn("lengthMismatch", issues)
        self.assertIn("missingLabel", issues)
        self.assertTrue(any(i.startswith("unexpectedKeys") for i in issues))
        foreign = ha.analyze_record("id", record([hand(0.3, 0.5)], ["fist"]), "like").issues
        self.assertIn("foreignLabel", foreign)

    def test_candidate_label_set_is_not_silently_merged(self):
        self.assertEqual(len(ha.CANDIDATE_V1), 18)
        self.assertNotIn("hand_heart2", ha.CANDIDATE_V1)
        self.assertEqual(len(set(ha.CANDIDATE_V1)), 18)


class AuditTool(unittest.TestCase):
    def test_deterministic_and_read_only(self):
        with tempfile.TemporaryDirectory() as root:
            for split in ha.SPLITS:
                os.makedirs(os.path.join(root, split, ".ipynb_checkpoints"))
                data = {f"{split}-{i}": record([hand(0.3, 0.5), hand(0.7, 0.5)], ["like", "no_gesture"],
                                               user_id=f"{split}{i % 3:031d}") for i in range(5)}
                with open(os.path.join(root, split, "like.json"), "w") as fh:
                    json.dump(data, fh)
                with open(os.path.join(root, split, ".ipynb_checkpoints", "like-checkpoint.json"), "w") as fh:
                    json.dump({}, fh)
            before = {p: os.stat(os.path.join(root, p)).st_mtime_ns for p in audit.discover(root)[1]}
            out1, out2 = os.path.join(root, "..", "a1.json"), os.path.join(root, "..", "a2.json")
            try:
                r = audit.run(root, out1, log=io.StringIO())
                audit.run(root, out2, log=io.StringIO())
                with open(out1, "rb") as f1, open(out2, "rb") as f2:
                    self.assertEqual(f1.read(), f2.read())
            finally:
                for p in (out1, out2):
                    if os.path.exists(p):
                        os.remove(p)
            self.assertEqual(before, {p: os.stat(os.path.join(root, p)).st_mtime_ns for p in before})
            self.assertEqual(r["files"]["canonicalCount"], 3)
            self.assertEqual(len(r["files"]["ignored"]), 3)
            self.assertEqual(r["candidateV1"]["like"]["train"]["usableHands"], 5)
            self.assertEqual(r["candidateV1"]["no_gesture"]["train"]["secondaryUsable"], 5)
            self.assertEqual(r["userOverlapBetweenSplits"],
                             {"train&val": 0, "train&test": 0, "val&test": 0, "train&val&test": 0})


def write_split_file(root, split, source, records):
    os.makedirs(os.path.join(root, split), exist_ok=True)
    with open(os.path.join(root, split, source + ".json"), "w") as fh:
        json.dump(records, fh)


def jittered(i, cx=0.5, cy=0.5):
    """Distinct (non-duplicate) hands: deterministic sub-cell offsets."""
    return hand(cx + 0.0005 * (i % 97), cy + 0.0005 * (i // 97 % 97))


def contains_landmark_array(obj, depth=0):
    if isinstance(obj, np.ndarray):
        return obj.ndim >= 2 and obj.shape[-1] == 2 and obj.shape[-2] in (21, 42)
    if depth > 6:
        return False
    if isinstance(obj, dict):
        return any(contains_landmark_array(v, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return any(contains_landmark_array(v, depth + 1) for v in obj)
    return False


class CrashRegressions(unittest.TestCase):
    """The v1 auditor built an n × n × 21 × 2 float64 tensor per (user, file) group, grouped every record without a
    user_id as ONE user, and was run twice in parallel — n ≈ 5,000 ⇒ ≈ 8.5 GB per process."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.root = os.path.join(self.tmp, "annotations")
        os.makedirs(self.root)
        self.out = os.path.join(self.tmp, "out.json")

    def run_audit(self, **kw):
        return audit.run(self.root, self.out, with_hash=False, log=io.StringIO(), **kw)

    def test_missing_user_ids_are_counted_never_grouped(self):
        a = hand(0.5, 0.5)
        recs = {f"u{i}": record([a], ["like"], user_id="a" * 32) for i in range(3)}
        recs["other"] = record([hand(0.2, 0.2)], ["like"], user_id="a" * 32)
        recs["b"] = record([a], ["like"], user_id="b" * 32)
        recs |= {f"m{i}": record([a], ["like"], user_id=None) for i in range(2)}
        recs["empty"] = record([a], ["like"], user_id="")
        write_split_file(self.root, "train", "like", recs)
        r = self.run_audit()
        self.assertEqual(r["splits"]["train"]["users"], 2)
        self.assertEqual(r["splits"]["train"]["missingUserIdRecords"], 3)
        self.assertEqual(r["sources"]["like"]["train"]["missingUserId"], 3)
        self.assertEqual(r["splits"]["train"]["recordsPerUser"]["p100"], 4)          # not 4 + 3
        self.assertEqual(r["temporal"]["imagesPerUserPerSingleHandSource"]["n"], 2)   # groups: a (4), b (1)
        self.assertEqual(r["temporal"]["imagesPerUserPerSingleHandSource"]["p100"], 4)
        near = r["temporal"]["nearDuplicateWithinUserAndFile"]
        self.assertEqual(near["single:images"], 5)                                   # missing-id hands excluded …
        self.assertEqual(near["single:imagesWithoutUserId"], 3)                      # … but counted
        self.assertEqual(near["single:imagesSharingGridCellWithSameUser"], 3)        # a's 3, never b's or missing
        self.assertEqual(r["temporal"]["identicalLandmarkSetsWithinFile"], 6)        # 7 identical sets of `a`
        self.assertEqual(r["candidateV1"]["like"]["train"]["usableHandUsers"], 2)
        self.assertNotIn("<missing>", json.dumps(r))

    def test_large_single_user_group_has_no_quadratic_allocation(self):
        n = 1500  # v1: 1500² × 21 × 2 × 8 B ≈ 756 MB for ONE temporary; this run must stay in tens of MB
        recs = {f"r{i}": record([jittered(i)], ["like"], user_id="c" * 32) for i in range(n)}
        recs |= {f"m{i}": record([jittered(i)], ["like"], user_id=None) for i in range(n)}
        write_split_file(self.root, "train", "like", recs)
        del recs
        tracemalloc.start()
        try:
            r = self.run_audit()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(r["temporal"]["imagesPerUserPerSingleHandSource"]["p100"], n)
        self.assertLess(peak, 64 * 2**20, f"peak traced allocation {peak / 2**20:.0f} MiB")

    def test_near_duplicate_state_is_per_file_digests_only(self):
        state = audit.new_file_state()
        aud = audit.Audit()
        for i in range(50):
            rec = ha.analyze_record(f"r{i}", record([jittered(i)], ["like"], user_id="d" * 32), "like")
            aud.add("train", "like", f"r{i}", {}, rec, state)
        self.assertFalse(contains_landmark_array(state))
        self.assertTrue(all(isinstance(k, (bytes, str)) for key in ("nearSingle", "exact") for k in state[key]))
        self.assertEqual(sum(state["nearSingle"].values()), 50)

    def test_retained_state_does_not_grow_with_landmark_data(self):
        aud = audit.Audit()

        def feed(start, stop):
            for f in range(start, stop, 500):  # 500-record "files"
                state = audit.new_file_state()
                for i in range(f, f + 500):
                    image_id = f"img-{i}"
                    raw = record([jittered(i), jittered(i, cx=0.2)], ["like", "no_gesture"],
                                 user_id=f"{i % 3:032d}")
                    aud.add("train", "like", image_id, raw, ha.analyze_record(image_id, raw, "like"), state)
                aud.end_file("train", "like", state)

        tracemalloc.start()
        try:
            feed(0, 500)
            gc.collect()
            base, _ = tracemalloc.get_traced_memory()
            feed(500, 4500)
            gc.collect()
            grown, _ = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        per_record = (grown - base) / 4000
        # 2 hands × 21 × 2 float64 = 672 B of raw landmarks per record (≥ 1.5 KB as ndarrays). What may remain is
        # the 8-byte image-id digest (a small int in a set).
        self.assertLess(per_record, 200, f"{per_record:.0f} B retained per record")
        self.assertFalse(contains_landmark_array(vars(aud)))

    def test_output_inside_annotations_is_refused(self):
        write_split_file(self.root, "val", "like", {"r": record([hand(0.5, 0.5)], ["like"])})
        os.symlink(os.path.join(self.root, "val"), os.path.join(self.tmp, "alias"))
        for bad in (os.path.join(self.root, "x.json"), os.path.join(self.root, "val", "x.json"),
                    os.path.join(self.tmp, "elsewhere", "..", "annotations", "x.json"),
                    os.path.join(self.tmp, "alias", "x.json")):
            with self.assertRaises(ValueError, msg=bad):
                audit.run(self.root, bad, with_hash=False, log=io.StringIO())
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                audit.main(["--root", self.root, "--out", bad, "--no-hash"])
            self.assertFalse(os.path.exists(bad))
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, "val"))), ["like.json"])

    @unittest.skipIf(audit.peak_rss_bytes() is None, "no getrusage on this platform")
    def test_rss_guard_aborts_without_writing_output(self):
        write_split_file(self.root, "val", "like", {"r": record([hand(0.5, 0.5)], ["like"])})
        with self.assertRaises(audit.MemoryLimitExceeded):
            self.run_audit(max_rss_bytes=1)
        self.assertFalse(os.path.exists(self.out))

    def test_second_concurrent_audit_is_refused(self):
        lock = os.path.join(self.tmp, "audit.lock")
        with audit.single_instance(lock):
            with self.assertRaises(audit.AlreadyRunning):
                with audit.single_instance(lock):
                    pass
        with audit.single_instance(lock):  # released after the first run ends
            pass

    def test_filters_select_exactly_one_file(self):
        for split in ha.SPLITS:
            for source in ("like", "fist"):
                write_split_file(self.root, split, source, {f"{split}-{source}": record([hand(0.5, 0.5)], [source])})
        r = self.run_audit(only={"like"}, splits={"val"})
        self.assertEqual([f["path"] for f in r["files"]["canonical"]], [os.path.join("val", "like.json")])

    def test_two_hand_and_no_gesture_breakdowns(self):
        a, b = hand(0.3, 0.5), hand(0.6, 0.5)
        recs = {
            "aligned": record([a, b], ["holy", "holy"], united="holy"),
            "swapped": record([a, b], ["holy", "holy"], landmarks=[b.tolist(), a.tolist()], united="holy"),
            "twice": record([a, b], ["holy", "holy"], landmarks=[b.tolist(), (b + 0.001).tolist()], united="holy"),
            "none": record([a, b], ["holy", "holy"], landmarks=[[], []], united="holy", user_id=None),
        }
        write_split_file(self.root, "val", "holy", recs)
        write_split_file(self.root, "val", "no_gesture", {"ng1": record([a], ["no_gesture"], user_id="e" * 32),
                                                          "ng2": record([a], ["no_gesture"], user_id=None)})
        write_split_file(self.root, "val", "like", {"l": record([a, b], ["like", "no_gesture"], user_id="f" * 32)})
        r = self.run_audit()
        t = r["twoHand"]["holy"]["counts"]
        self.assertEqual(t["val:assoc=own,own"], 1)
        self.assertEqual(t["val:assoc=other,other"], 1)       # swapped landmark ↔ box order, still a strict pair
        self.assertEqual(t["val:assoc=none,none"], 1)
        self.assertEqual(t["val:pairsStrict"], 2)
        self.assertEqual(t["val:missingUserId"], 1)
        self.assertEqual(t["val:boxIoU=0"], 4)
        dist = r["twoHand"]["holy"]["geometry"]["landmarkSetMeanDistOverPalmScale"]
        self.assertEqual(dist["n"], 3)
        self.assertLess(dist["min"], 0.1)                     # "twice": the same hand landmarked for both boxes
        ng = r["noGesture"]
        self.assertEqual(ng["counts"]["val:dedicated:usable"], 2)
        self.assertEqual(ng["counts"]["val:dedicated:usableMissingUser"], 1)
        self.assertEqual(ng["counts"]["val:secondary:usable"], 1)
        self.assertEqual(ng["usableHandUsers"], {"dedicated": {"train": 0, "val": 1, "test": 0},
                                                 "secondary": {"train": 0, "val": 1, "test": 0},
                                                 "union": {"train": 0, "val": 2, "test": 0}})
        self.assertEqual(r["sources"]["no_gesture"]["val"]["usableMissingUser:no_gesture"], 1)

    def test_reader_refuses_to_buffer_an_undecodable_file(self):
        fd, path = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as fh:
            fh.write('{"a": [' + "1, " * 5000)
        self.addCleanup(os.remove, path)
        with self.assertRaisesRegex(ValueError, "no decodable record"):
            list(ha.iter_records(path, chunk_size=64, max_pending=1000))


if __name__ == "__main__":
    unittest.main()
