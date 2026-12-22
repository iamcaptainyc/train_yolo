"""Offline RealCars part inference on car crops."""

import hashlib
import os
from pathlib import Path

from cache import fingerprint
from inventory import HOME

WEIGHT = HOME / "weights/parts/best_yolo11s_seg_realcars_800.pt"
SHA256 = "0dc76024aa96ae50df854955059d98fa0fda493fecbbdc4892695755969edfef"
NAMES = (
    "Back-bumper Back-door Back-wheel Back-window Back-windshield Fender "
    "Front-bumper Front-door Front-wheel Front-window Grille Headlight Hood "
    "License-plate Mirror Quarter-panel Rocker-panel Roof Tail-light Trunk Windshield"
).split()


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
