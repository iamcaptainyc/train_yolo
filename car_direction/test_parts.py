import unittest
import numpy as np

from part_fusion import (
    part_features,
    GRILLE,
    correction,
    folds_for_images,
    experiment,
    ARMS,
    EYE,
)
from parts_eval import compare, transition


class PartsTests(unittest.TestCase):
    def test_stat_identity(self):
        t = np.array([1, 1, 1, 2, 3])
        b = np.array([1, 2, 3, 2, 1])
        a = np.array([1, 1, 2, 1, 1])
        q = compare(t, b, a, np.arange(len(t)), True)
        self.assertEqual(q["fixed"], 1)
        self.assertEqual(q["regressed"], 1)
        self.assertEqual(q["changed_wrong"], 1)
        self.assertEqual(q["unchanged_correct"], 1)
        self.assertEqual(q["unchanged_wrong"], 1)
        self.assertEqual(q["net"], 0)
        self.assertEqual(transition(1, 3, 2), "changed_wrong")
        with self.assertRaises(ValueError):
            compare(t, b, a * 0, np.arange(len(t)))

    def test_no_grille_no_grille_correction(self):
        grille = [GRILLE, 0.8, 0.16, 0.25, 0.55, 0.35, 0.4]
        tail = [18, 0.92, 0.04, 0.8, 0.6, 0.25, 0.3]
        x = part_features([[tail], [grille], [], [grille, tail]])
        np.testing.assert_allclose(x[1, GRILLE], [0.8, 0, 0.4, 0.4])
        base = EYE[[1, 2, 0, 1]]
        self.assertFalse(correction(x, base, "grille")[[0, 2]].any())
        self.assertFalse(correction(x, base, "without_grille")[[1, 2]].any())
        self.assertTrue(correction(x, base, "all_parts")[3].any())
        with self.assertRaises(ValueError):
            part_features([[[21, 0.5, 0.2, 0.3, 0.4, 0.5, 0.6]]])

    def test_no_label_required_at_test(self):
        truth = np.tile([1, 2, 3], 5)
        images = np.repeat(np.arange(5), 3)
        folds = folds_for_images(images)
        for i in range(5):
            self.assertEqual(len(set(folds[images == i])), 1)
        x = dict(
            features=EYE[truth - 1], parts=part_features([[]] * 15), legacy=truth[::-1]
        )
        val = dict(**x, image=images, truth=truth)
        results, _ = experiment(val, {"blind": x})
        for name, s in results["blind"].items():
            np.testing.assert_array_equal(
                s["before"], truth if name == "angular" else x["legacy"]
            )
            for arm in ARMS:
                np.testing.assert_array_equal(s[arm], s["before"])
