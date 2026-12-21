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

            def lookup(uid):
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
            self.assertEqual(stats["totals"]["images"], 4)
            self.assertEqual(stats["totals"]["cars"], 6)
            self.assertEqual(stats["totals"]["other"], 20)
            self.assertEqual(stats["totals"]["changed"], 4)
            self.assertEqual(stats["totals"]["trusted_images"], 2)
            first = out / "labels/train/1.txt"
            first.write_bytes(first.read_bytes().replace(b"25 ", b"26 "))
            self.assertIn(b"25 ", (src / "labels/train/1.txt").read_bytes())
            with self.assertRaises(ValueError):
                verify(src, out)
            with self.assertRaises(FileExistsError):
                publish(records, data, out, lookup, models, cfg, {})
