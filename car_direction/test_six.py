import codecs
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import argparse
import yaml
from inventory import ROOT, SPLITS, inspect_source, scan
from relabel_six import main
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

    def source(self, root, labels):
        src = root / "source"
        names = yaml.safe_load((ROOT / "configs/coco_sentry46.yaml").read_text())[
            "names"
        ]
        for split, files in labels.items():
            for name, raw in files.items():
                im = src / "images" / split / (name + ".jpg")
                txt = src / "labels" / split / (name + ".txt")
                im.parent.mkdir(parents=True, exist_ok=True)
                txt.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (100, 100)).save(im)
                txt.write_bytes(raw)
        cfg = dict(path=str(src), names=names, **{k: f"images/{k}" for k in labels})
        (src / "data.yaml").write_text(yaml.safe_dump(cfg))
        return src, names, scan(inspect_source(src), SPLITS)

    def test_full_export_and_detect_tampering(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            out = root / "out"
            out.mkdir()
            other = codecs.BOM_UTF8 + b"0  .50 .2 .3 .2\r\n33 .7 .7 .3 .3"
            small = b"1 .5 .5 .15 .45\n"
            mixed = small + b"25 .5 .5 .05 .1\r\n3 .5 .5 .25 .16\n"
            src, names, records = self.source(
                root,
                {
                    "train": {"a": mixed, "b": small},
                    "val": {"c": other, "d": b""},
                    "test": {"e": b" \n"},
                },
            )
            self.assertEqual(len(records), 5)
            chosen = retained(records, 16)
            self.assertEqual(len(chosen), 1)
            (car,) = chosen[0]["cars"]
            pred = (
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
            args = (records, src, out, out, names, 16, {car["id"]: pred}, {})
            build(*args)
            stats = verify(*args)["totals"]
            self.assertEqual(
                (
                    stats["images"],
                    stats["car_images"],
                    stats["empty"],
                    stats["removed"],
                    stats["other"],
                ),
                (5, 2, 3, 2, 3),
            )
            self.assertTrue(
                (out / "images/val/c.jpg").samefile(src / "images/val/c.jpg")
            )
            self.assertEqual((out / "labels/val/c.txt").read_bytes(), other)
            self.assertEqual(
                (out / "labels/train/a.txt").read_bytes(),
                b"25 .5 .5 .05 .1\r\n2 .5 .5 .25 .16\n",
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
            (out / "labels/val/c.txt").write_bytes(b"")
            with self.assertRaises(ValueError):
                verify(*args)
            self.assertEqual((src / "labels/val/c.txt").read_bytes(), other)

    def test_car_only_inventory_rejected_even_if_report_agrees(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            src, names, records = self.source(
                root, {"train": {"x": b"1 .5 .5 .1 .1\n", "y": b"0 .5 .5 .1 .1\n"}}
            )
            out = root / "out"
            out.mkdir()
            args = ([r for r in records if r["cars"]], src, out, out, names, 16, {}, {})
            build(*args)
            with self.assertRaisesRegex(ValueError, "incomplete source split"):
                verify(*args)

    def test_no_eligible_cars_does_not_load_models(self):
        for row in (b"0 .5 .5 .1 .1\n", b"1 .5 .5 .15 .4\n"):
            with self.subTest(row=row), TemporaryDirectory() as work:
                root = Path(work)
                src, names, records = self.source(root, {"train": {"no-car": row}})
                out = root / "out"
                main(
                    argparse.Namespace(
                        source=src,
                        output=out,
                        min_short_px=16,
                        batch=1,
                        device="cpu",
                        verify_only=False,
                    )
                )
                result = row if row.startswith(b"0") else b""
                self.assertEqual((out / "labels/train/no-car.txt").read_bytes(), result)
                self.assertTrue((out / "REPORT.md").is_file())
