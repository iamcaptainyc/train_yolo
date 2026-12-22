"""Offline 5-model checks, independent of weights or GPU."""

import unittest

import yaml

from decision import fuse
from five import MODELS, discrete, evaluate_five
from inventory import HOME


def probs(i):
    return [int(n == i) for n in range(8)]


def dino(i):
    return dict(directions=[0, 45, 90, 135, 180, 135, 90, 45], probabilities=[probs(i)] * 3)


def results(cid):
    deg = {1: 12, 2: 172, 3: 88}[cid]
    angles = [deg, deg, 360 - deg]
    return dict(
        cfv=angles,
        cfv_reference=dict(cls=cid, count=13, score=0.8),
        kitti=angles,
        orient=angles,
        dinov3=dino({1: 0, 2: 4, 3: 2}[cid]),
        keypoints=dict(cls=cid, valid=True),
    )


class Five(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((HOME / "configs/fusion.yaml").read_text())
        self.cfg.update(mode="five")
        self.raw = results(1)
        self.cal = dict(
            cfv=dict(zero=0),
            kitti=dict(zero=0),
            orient=dict(zero=0),
            reference_score={"1": 0.6, "2": 0.6, "3": 0.6},
            voting={m: dict(weights={"1": 0.96, "2": 0.95, "3": 0.94}) for m in MODELS},
        )

    def vote(self, **changes):
        return fuse(2, self.raw | changes, self.cal, self.cfg, 40)[:3]

    def test_end_conflict_and_landmark_veto(self):
        self.assertEqual(self.vote(), (1, True, "consensus_5"))
        self.assertEqual(self.vote(dinov3=dino(4)), (2, False, "opposite_end_conflict"))
        self.assertEqual(self.vote(keypoints=dict(cls=3, valid=True)), (2, False, "keypoint_conflict"))
        self.assertEqual(self.vote(keypoints=dict(cls=0, valid=False)), (1, True, "consensus_4"))
        self.assertEqual(
            self.vote(dinov3=dino(7), keypoints=dict(cls=0, valid=False)), (1, True, "consensus_3")
        )
        self.assertEqual(self.vote(orient=[45] * 3, kitti=[45] * 3), (2, False, "no_stable_angle"))
        self.assertEqual(fuse(2, self.raw, self.cal, self.cfg, 15.9)[:2], (2, False))
        with self.assertRaises(ValueError):
            fuse(25, self.raw, self.cal, self.cfg, 40)

    def test_cfv_single_vote_no_missing_model(self):
        self.assertEqual(self.vote(cfv=[179, 180, 181]), (1, True, "consensus_5"))
        self.assertEqual(
            self.vote(orient=[45] * 3, dinov3=dino(1), keypoints=dict(cls=0, valid=False)),
            (2, False, "split_or_uncertain"),
        )
        for key in self.raw:
            raw = self.raw.copy()
            del raw[key]
            with self.assertRaisesRegex(ValueError, "incomplete"):
                fuse(2, raw, self.cal, self.cfg, 48)

    def test_diagonal_rejection_and_mirror_invariance(self):
        for i in (1, 3, 5, 7):
            self.assertNotEqual(discrete(dino(i), self.cfg)["status"], "ok")
        p = dino(2)
        p["probabilities"][2] = probs(6)
        self.assertEqual(discrete(p, self.cfg)["cls"], 3)
        self.assertEqual(discrete(p, self.cfg)["status"], "ok")
        p["probabilities"][2][6] = float("nan")
        with self.assertRaises(ValueError):
            discrete(p, self.cfg)

    def test_calibration_and_rejected_cases(self):
        cars = [dict(old=c, id=c, short_px=40) for c in (1, 2, 3) for _ in range(20)]
        rec = [dict(cars=cars)]
        calibration = evaluate_five(rec, results, self.cfg)
        self.assertEqual(set(calibration["voting"]), set(MODELS))
        for c in cars[:20]:
            c["short_px"] = 10
        metrics = evaluate_five(rec, results, self.cfg, calibration)["accepted_only"]
        self.assertEqual((metrics["accepted"], metrics["correct"], metrics["total"]), (40, 40, 60))
