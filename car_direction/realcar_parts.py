"""Offline RealCars part inference on cached reference vehicles only."""

import hashlib
import json
import os
from pathlib import Path

from cache import fingerprint, run_model
from inventory import HOME, load_dataset, read_original, scan

WEIGHT = HOME / "weights/parts/best_yolo11s_seg_realcars_800.pt"
SHA256 = "0dc76024aa96ae50df854955059d98fa0fda493fecbbdc4892695755969edfef"
NAMES = (
    "Back-bumper Back-door Back-wheel Back-window Back-windshield Fender "
    "Front-bumper Front-door Front-wheel Front-window Grille Headlight Hood "
    "License-plate Mirror Quarter-panel Rocker-panel Roof Tail-light Trunk Windshield"
).split()
CACHE = HOME / "cache/realcars800.sqlite"


def datasets(external=None):
    """Verify the cached label rows and reject image overlaps."""
    val, test = json.loads((HOME / "cache/reference.json").read_text(encoding="utf8"))
    splits = {"val": val, "test": test}
    if external:
        splits["external"] = scan(load_dataset(external), ["test"], reference=True)
    seen = set()
    for key, records in splits.items():
        if not records:
            raise ValueError(f"Empty evaluation set: {key}")
        for r in records:
            if r["split"] != ("val" if key == "val" else "test"):
                raise ValueError(f"Wrong split in {key}")
            read_original(r)
            h = hashlib.sha256(Path(r["path"]).read_bytes()).digest()
            if h in seen:
                raise ValueError(f"Duplicate evaluation image: {r['path']}")
            seen.add(h)
    return splits


class RealCars:
    name = "realcars800"

    def __init__(self, device):
        from importlib.metadata import version

        self.device = device
        if hashlib.sha256(WEIGHT.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Unexpected weights: {WEIGHT}")
        self.version = fingerprint(
            [WEIGHT, HOME / "cache.py", Path(__file__)], version("ultralytics")
        )

    def load(self):
        os.environ.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
        from ultralytics import YOLO

        self.model = YOLO(str(WEIGHT))
        if self.model.task != "segment" or self.model.names != dict(enumerate(NAMES)):
            raise ValueError("Unexpected segmenter or part order")

    def predict(self, batch):
        import torch

        outputs = self.model.predict(
            [v[0] for v in batch],
            device=self.device,
            imgsz=800,
            batch=len(batch),
            rect=False,
            retina_masks=True,
            conf=0.25,
            iou=0.7,
            save=False,
            verbose=False,
        )
        records = []
        for r in outputs:
            if not len(r.boxes):
                records.append([])
                continue
            if r.masks is None or tuple(r.masks.data.shape[-2:]) != tuple(r.orig_shape):
                raise ValueError("Masks do not match crop")
            areas = r.masks.data.flatten(1).mean(1, dtype=torch.float32)
            items = torch.cat(
                [
                    r.boxes.cls[:, None],
                    r.boxes.conf[:, None],
                    areas[:, None],
                    r.boxes.xywhn,
                ],
                dim=1,
            )
            records.append(items.cpu().tolist())
        return records


def predict(splits, device, batch):
    import torch
    import cv2

    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    items = [r for records in splits.values() for r in records]
    model = RealCars(device)
    out = run_model(model, items, batch, 4, CACHE)
    return model.version, out
