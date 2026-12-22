import codecs
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from inventory import HOME, sha, stamp
from realcar_parts import NAMES
from six_audit import verify
from six_fusion import eligible, retained
from six_output import build, edit
from vote_six import structural_features, design, direction, select


class VoteTests(unittest.TestCase):
    def test_require_two_votes_even_against_large_weight(self):
        votes = np.array([[1, 2, 2, 3, 0, 0], [1, 1, 2, 2, 3, 0]])
        weights = np.array(
            [[0.99, 0.1, 0.1, 0.25, 0, 0], [0.3, 0.3, 0.4, 0.4, 0.95, 0]]
        )
        best, _, w = select(votes, weights)
        self.assertEqual(best.tolist(), [2, 2])
        self.assertTrue(np.all(2 * w.max(1) <= w.sum(1) + 1e-12))
        with self.assertRaises(ValueError):
            select(votes * 0, weights)

    def test_grille_alone_controls_realcar_front_vote(self):
        def part(name):
            return [NAMES.index(name), 0.7, 0.07, 0.5, 0.5, 0.3, 0.2]

        groups = [
            ["Headlight"],
            ["Tail-light"],
            ["Grille", "Trunk"],
            ["Hood"],
            ["Trunk"],
            ["Front-door"],
        ]
        x = structural_features([[part(n) for n in row] for row in groups])
        active, z = design("realcars", x)
        self.assertEqual(active.tolist(), [False, False, True, False, True, True])
        p = direction("realcars", z, np.array([[0, 3, 0], [8, 0, 0], [4, 0, 0]]))
        self.assertEqual(p.tolist(), [1, 0, 0])
        self.assertEqual(
            direction(
                "realcars", z, np.array([[0, 0, 1], [0, 3, 0], [0, 0, 4]])
            ).tolist(),
            [1, 2, 3],
        )

    def test_small_box_filter_and_label_preservation(self):
        self.assertTrue(eligible(16))
        self.assertTrue(eligible(15.99999999998))
        self.assertFalse(eligible(15.9999))
        with self.assertRaises(ValueError):
            eligible(float("nan"))
        data = [
            {"cars": [{"short_px": 15}, {"short_px": 16}]},
            {"cars": [{"short_px": 3}]},
        ]
        self.assertEqual(retained(data, 16), [{"cars": [{"short_px": 16}]}])
        raw = codecs.BOM_UTF8 + b"1 .5 .5 .1 .1\n0 .5 .3 .4 .4\r\n  2   .6 .6 .2 .2"
        self.assertEqual(
            edit(raw, {3: (2, 3)}, {1}),
            codecs.BOM_UTF8 + b"0 .5 .3 .4 .4\r\n  3   .6 .6 .2 .2",
        )
        with self.assertRaises(ValueError):
            edit(raw, {3: (2, 3)}, {1, 2})

    def test_export_and_detect_tampering(self):
        with TemporaryDirectory(dir=HOME / "tmp") as work:
            src = Path(work) / "src"
            out = Path(work) / "out"
            out.mkdir()
            recs = []
            for name in ("a", "b"):
                im = src / "images" / "train" / (name + ".jpg")
                txt = src / "labels" / "train" / (name + ".txt")
                im.parent.mkdir(parents=True, exist_ok=True)
                txt.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (100, 100)).save(im)
                raw = b"1 .5 .5 .15 .45\n"
                cars = [dict(line=1, old=1, id=name, short_px=15)]
                if name == "a":
                    raw += b"25 .5 .5 .05 .1\r\n3 .5 .5 .25 .16\n"
                    cars.append(dict(line=3, old=3, id="c", short_px=16))
                txt.write_bytes(raw)
                recs.append(
                    dict(
                        path=str(im),
                        split="train",
                        stamp=list(stamp(im)),
                        sha=sha(raw),
                        cars=cars,
                    )
                )
            data = {
                "c": (
                    2,
                    2,
                    [0.8, 2.0, 0.0],
                    [0.8, 2.0, 0.0],
                    0,
                    "",
                    [1, 1, 2, 2, 2, 0],
                    [0.4, 0.4, 0.9, 0.8, 0.3, 0.0],
                    0.0,
                )
            }
            args = (
                recs,
                src,
                out,
                out,
                dict(enumerate(map(str, range(46)))),
                16,
                data,
                {},
            )
            build(*args)
            stats = verify(*args)["totals"]
            self.assertEqual(
                (stats["empty"], stats["removed"], stats["other"]), (1, 2, 1)
            )
            self.assertEqual(
                (out / "train_nonempty.txt").read_text().splitlines(),
                ["./images/train/a.jpg"],
            )
            with (out / "decisions.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(
                    [r["status"] for r in csv.DictReader(f)],
                    ["removed_small", "rescored", "removed_small"],
                )
            (out / "labels/train/a.txt").write_bytes(b"")
            with self.assertRaises(ValueError):
                verify(*args)
