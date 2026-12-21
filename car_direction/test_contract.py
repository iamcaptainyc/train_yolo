"""Run from car_direction with python -m unittest test_contract."""

import unittest

from decision import ANGLES, folded, classify, fuse, summarize
from inventory import rewrite
from publish import assert_labels


class Contract(unittest.TestCase):
    def setUp(self):
        self.options = dict(boundary=5, tta_spread=20, model_spread=25, min_weight_share=0.60)
        self.models = {name: dict(zero=0, weights={"1": 1, "2": 1, "3": 1}) for name in ANGLES}
        self.models["keypoints"] = dict(enabled=True)

    def vote(self, old, values, support=None):
        raw = {m: [a, a, 360 - a] for m, a in zip(ANGLES, values)}
        raw["keypoints"] = dict(valid=support is not None, cls=support)
        return fuse(old, raw, self.models, self.options)[:2]

    def test_examples(self):
        self.assertEqual(self.vote(2, (15, 21, 18), 1), (1, True))
        self.assertEqual(self.vote(1, (85, 96, 88), 3), (3, True))
        self.assertEqual(self.vote(3, (170, 160, 175)), (2, True))
        self.assertEqual(self.vote(2, (20, 25, 160), 1), (1, True))
        self.assertEqual(self.vote(2, (20, 25, 160), 2), (2, False))
        self.assertEqual(self.vote(3, (43, 48, 42)), (3, False))
        self.assertEqual(self.vote(1, (10, 90, 170)), (1, False))
        self.assertEqual(self.vote(2, (12, 13, 14), 2), (2, False))
        self.assertEqual(self.vote(2, (20, 25, 160)), (2, False))

    def test_resolution_and_pair_veto(self):
        cfg = dict(self.options, mode="pair", min_short_px=16, reference_votes=12)
        self.models["reference_score"] = {"1": 0.55, "2": 0.57, "3": 0.45}
        raw = dict(
            cfv=[179, 178, 170], orient=[1, 359, 5], cfv_reference=dict(cls=1, count=12, score=0.7)
        )
        self.assertEqual(fuse(2, raw, self.models, cfg, 16)[:2], (1, True))
        self.assertEqual(fuse(2, raw, self.models, cfg, 15.999)[:2], (2, False))
        for update in (dict(cls=2), dict(count=11), dict(score=0.30)):
            case = dict(raw, cfv_reference={**raw["cfv_reference"], **update})
            self.assertEqual(fuse(2, case, self.models, cfg, 40)[:2], (2, False))

    def test_flips_and_boundaries(self):
        self.assertEqual([classify(folded(a, 0)) for a in (45, 135, 181, 270, 359)], [1, 2, 2, 3, 1])
        self.assertEqual(summarize([91, 92, 89], 90, self.options)["cls"], 1)
        self.assertEqual(summarize([180, 2, 179], 0, self.options)["status"], "unstable")
        self.assertEqual(summarize([170, 180, 190], 180, self.options)["cls"], 1)
        with self.assertRaises(ValueError):
            self.vote(25, (1, 3, 5))

    def test_preserve_every_other_label_and_every_coordinate(self):
        original = (
            b"\xef\xbb\xbf0 0.7 0.2 0.1 0.1\r\n  1\t0.2000 0.10 0.1 0.1\r\n\n"
            b"25 0.2000 0.10 0.1 0.1\n26 0.2000 0.10 0.1 0.1\n"
            b"2 0.33 0.44 0.1 0.1\n33 0.70 0.2 0.1 0.1"
        )
        changes = {2: (1, 2), 6: (2, 3)}
        result = rewrite(original, changes)
        self.assertEqual(result, original.replace(b"1\t", b"2\t").replace(b"2 0.33", b"3 0.33"))
        assert_labels(original, result, changes)
        with self.assertRaises(ValueError):
            rewrite(original, {4: (25, 1)})
        with self.assertRaises(ValueError):
            assert_labels(original, result.replace(b"25 ", b"26 "), changes)
        with self.assertRaises(ValueError):
            assert_labels(original, result.replace(b"0.33", b"0.34"), changes)
