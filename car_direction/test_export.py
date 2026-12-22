"""Exercise the entire export with deterministic decisions, independent of GPU and downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import yaml
from PIL import Image

from decision import ANGLES
from inventory import HOME, ROOT, inspect_source, scan, SPLITS
from publish import publish
from verify import verify


class ExportTest(unittest.TestCase):
    def test_mixed_frame(self):
        self.check_export("ensemble")

    def test_two_model_export(self):
        self.check_export("pair")

    def test_five_model_export(self):
        self.check_export("five")

    def check_export(self, mode):
        (HOME / "tmp").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=HOME / "tmp") as temp:
            top = Path(temp)
            src = top / "src"
            out = top / "out"
            cfg = yaml.safe_load((HOME / "configs/fusion.yaml").read_text())
            cfg["mode"] = mode
            names = yaml.safe_load((ROOT / "configs/coco_sentry46.yaml").read_text())["names"]
            for split in ("train", "val"):
                images = src / "images" / split
                labels = src / "labels" / split
                images.mkdir(exist_ok=True, parents=True)
                labels.mkdir(exist_ok=True, parents=True)
                for i in range(3):
                    Image.new("RGB", (160, 80), (0, 20, i)).save(images / f"{i}.jpg")
                    rows = [0, 25, 26, 33, 9] + [[], [2], [3, 2]][i]
                    (labels / f"{i}.txt").write_bytes(
                        b"".join(f"{c} 0.5 0.5 0.300 0.400\r\n".encode() for c in rows)
                    )
            (src / "data.yaml").write_text(
                yaml.safe_dump(
                    dict(names=names, nc=46, path=str(src), train="images/train", val="images/val")
                )
            )
            data = inspect_source(src)
            records = scan(data, SPLITS)
            self.assertEqual(len(records), 4)
            models = {m: dict(zero=0, weights={"1": 1, "2": 1, "3": 1}) for m in ANGLES}
            models["keypoints"] = dict(enabled=True)
            models["reference_score"] = {str(c): 0.5 for c in (1, 2, 3)}

            if mode == "five":
                from five import MODELS
                from test_five import results

                models["voting"] = {m: dict(weights={"1": 1, "2": 1, "3": 1}) for m in MODELS}

            def lookup(uid):
                if mode == "five":
                    evidence = results(1)
                    if uid.endswith(":7"):
                        evidence["keypoints"] = dict(valid=True, cls=2)
                    return evidence
                deg = 45 if uid.endswith(":7") else 10
                if mode == "pair":
                    return dict(
                        cfv=[180, 174, 181],
                        orient=[deg, deg, 360 - deg],
                        cfv_reference=dict(cls=1, score=0.78, count=12),
                    )
                return {
                    **{m: [deg, deg, 360 - deg] for m in ANGLES},
                    "keypoints": dict(valid=False, cls=0),
                }

            publish(records, data, out, lookup, models, cfg, {})
            stats = verify(src, out)
            if mode == "five":
                import csv
                import json

                with (out / "decisions.csv").open(encoding="utf-8-sig") as f:
                    entries = list(csv.DictReader(f))
                self.assertEqual(len(entries), 6)
                for row in entries:
                    self.assertEqual(set(json.loads(row["model_votes"])), set(MODELS))
                    self.assertEqual(int(row["dinov3_class"]), 1)
                self.assertIn("五票一致", (out / "REPORT.md").read_text())
            self.assertEqual(stats["image_hardlinks_checked"], 4)
            self.assertEqual(stats["independent_labels_checked"], 4)
            self.assertEqual(stats["unchanged_non_car_rows"], 20)
            self.assertEqual(stats["unchanged_car_coordinates"], 6)
            self.assertEqual(stats["five_model_rows_replayed"], 6 if mode == "five" else 0)
            self.assertEqual(stats["totals"]["images"], 4)
            if mode == "five":
                log = out / "decisions.csv"
                before = log.read_bytes()
                log.write_bytes(before.replace(b"consensus_5", b"consensus_3", 1))
                with self.assertRaisesRegex(ValueError, "Decision mismatch"):
                    verify(src, out)
                log.write_bytes(before)
            self.assertEqual(stats["totals"]["cars"], 6)
            self.assertEqual(stats["totals"]["other"], 20)
            self.assertEqual(stats["totals"]["changed"], 4)
            self.assertEqual(stats["totals"]["trusted_images"], 2)
            self.assertEqual(stats["unique_image_inodes"], 4)
            self.assertGreater(stats["shared_image_bytes"], 0)
            self.assertGreaterEqual(stats["sample_hardlink"]["links"], 2)
            image = out / "images/train/1.jpg"
            original = src / "images/train/1.jpg"
            pixels = image.read_bytes()
            image.unlink()
            image.write_bytes(pixels)
            with self.assertRaisesRegex(ValueError, "Wrong image"):
                verify(src, out)
            image.unlink()
            image.hardlink_to(original)
            verify(src, out)
            first = out / "labels/train/1.txt"
            first.write_bytes(first.read_bytes().replace(b"25 ", b"26 "))
            self.assertIn(b"25 ", (src / "labels/train/1.txt").read_bytes())
            with self.assertRaises(ValueError):
                verify(src, out)
            with self.assertRaises(FileExistsError):
                publish(records, data, out, lookup, models, cfg, {})
