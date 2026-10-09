"""Tests for the Body Actions V1 window policy. Run: python3 -m unittest discover -s research/body-actions/training -v"""
import random
import unittest
from collections import Counter

import window_policy as wp


def flags(n, scale=True):
    return ("2" if scale else "1") * n


def real_indices(plan):
    return [k for k in plan if k is not None]


class EvaluationWindows(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((wp.T, wp.STRIDE, wp.SPAN, wp.MIN_SCALE_STEPS), (30, 2, 59, 15))

    def test_long_recording_windows_end_aligned_every_5_frames_and_full(self):
        plans = wp.eval_plans(100)
        self.assertEqual([p[-1] for p in plans], [99, 94, 89, 84, 79, 74, 69, 64, 59])
        for p in plans:
            self.assertEqual(len(p), 30)
            self.assertNotIn(None, p)
            self.assertEqual([b - a for a, b in zip(p, p[1:])], [2] * 29)

    def test_exactly_one_span(self):
        self.assertEqual(wp.eval_plans(59), [list(range(0, 59, 2))])

    def test_short_recording_one_window_ending_at_last_frame_earlier_steps_missing(self):
        (p,) = wp.eval_plans(40)
        self.assertEqual(p[-1], 39)
        self.assertEqual(p.count(None), 10)
        self.assertEqual(p[:10], [None] * 10)
        self.assertEqual(real_indices(p), list(range(1, 40, 2)))

    def test_deterministic(self):
        for n in (29, 40, 58, 59, 60, 131):
            self.assertEqual(wp.eval_plans(n), wp.eval_plans(n))

    def test_usability_is_the_preprocessing_v1_rule(self):
        (p,) = wp.eval_plans(40)  # 20 real steps
        f = list(flags(40))
        self.assertTrue(wp.is_usable(p, "".join(f)))
        for k in real_indices(p)[:6]:  # 14 scale steps left
            f[k] = "1"
        self.assertFalse(wp.is_usable(p, "".join(f)))
        f[real_indices(p)[0]] = "2"  # 15
        self.assertTrue(wp.is_usable(p, "".join(f)))
        self.assertFalse(wp.usable_eval_plans(flags(28)))  # 14 steps can never reach 15


class TrainingPlans(unittest.TestCase):
    def test_plans_only_select_real_source_frames_or_missing(self):
        rng = random.Random(1)
        for _ in range(3000):
            n = rng.randint(29, 200)
            v = rng.randint(15, min(30, (n + 1) // 2))
            p = wp.random_plan(rng, n, v)
            self.assertEqual(len(p), 30)
            real = real_indices(p)
            self.assertEqual(len(real), v)
            self.assertTrue(all(isinstance(k, int) and 0 <= k < n for k in real))
            self.assertEqual(len(set(real)), v)  # no repeated pose
            self.assertEqual([b - a for a, b in zip(real, real[1:])], [2] * (v - 1))  # consecutive source steps
            first, last = p.index(real[0]), 29 - p[::-1].index(real[-1])
            self.assertEqual(p[first:last + 1], real)  # one contiguous visible block, missing elsewhere

    def test_too_short_is_refused_not_padded_with_poses(self):
        with self.assertRaises(ValueError):
            wp.random_plan(random.Random(0), 20, 15)


def synthetic(lengths_by_label):
    return [dict(label=c, flags=flags(n)) for c, ns in lengths_by_label.items() for n in ns]


class Sampler(unittest.TestCase):
    def test_reproducible_under_fixed_seed(self):
        recs = synthetic({0: [40, 80, 120], 1: [45, 70, 200]})
        a = wp.RecordingBalancedSampler(recs, random.Random(42))
        b = wp.RecordingBalancedSampler(recs, random.Random(42))
        self.assertEqual([a.draw() for _ in range(500)], [b.draw() for _ in range(500)])
        c = wp.RecordingBalancedSampler(recs, random.Random(43))
        self.assertNotEqual([a.draw() for _ in range(50)], [c.draw() for _ in range(50)])

    def test_recording_not_window_is_the_unit(self):
        # all recordings can show 30 steps → each recording ≈ equally likely, whatever its length (60 vs 600 frames)
        recs = synthetic({0: [60, 600], 1: [60, 600]})
        s = wp.RecordingBalancedSampler(recs, random.Random(3))
        hits = Counter(s.draw()[0] for _ in range(40000))
        for i in range(4):
            self.assertAlmostEqual(hits[i] / 40000, 0.25, delta=0.01)

    def test_visible_length_is_independent_of_class(self):
        # class 0 is all short recordings (≤ 22 steps) except one long one; class 1 all long
        recs = synthetic({0: [30, 36, 44, 44, 120], 1: [100, 120, 140, 160, 180]})
        s = wp.RecordingBalancedSampler(recs, random.Random(5))
        vis = {0: Counter(), 1: Counter()}
        for _ in range(60000):
            i, p = s.draw()
            vis[recs[i]["label"]][30 - p.count(None)] += 1
        for v in range(15, 31):
            f0 = vis[0][v] / sum(vis[0].values())
            f1 = vis[1][v] / sum(vis[1].values())
            self.assertAlmostEqual(f0, f1, delta=0.01)
            self.assertAlmostEqual(f0, 1 / 16, delta=0.01)

    def test_reassignment_keeps_the_class(self):
        recs = synthetic({0: [30, 120], 1: [30, 120]})
        s = wp.RecordingBalancedSampler(recs, random.Random(9))
        labels = Counter(recs[s.draw()[0]]["label"] for _ in range(20000))
        self.assertAlmostEqual(labels[0] / 20000, 0.5, delta=0.015)

    def test_missing_source_frames_stay_missing_and_unusable_windows_are_redrawn(self):
        f = "2" * 20 + "0" * 30 + "2" * 50  # an observation gap in the middle
        s = wp.RecordingBalancedSampler([dict(label=0, flags=f)], random.Random(2))
        for _ in range(2000):
            _, p = s.draw()
            self.assertTrue(wp.is_usable(p, f))
            self.assertGreaterEqual(sum(1 for k in p if k is not None and f[k] == "2"), 15)

    def test_refuses_a_class_that_cannot_realize_full_windows(self):
        with self.assertRaises(ValueError):
            wp.RecordingBalancedSampler(synthetic({0: [40], 1: [120]}), random.Random(0))


if __name__ == "__main__":
    unittest.main()
