"""Apollo-24 landmarks supply one independent geometric check for a given vehicle."""

from pathlib import Path
import numpy as np
from PIL import Image
import torch

from cache import fingerprint
from inventory import HOME
from .geometry import geometry, read_template
from .network import ApolloCIF, peaks


class Keypoints:
    name = "keypoints"

    def __init__(self, device, cfg):
        self.device = device
        self.path = HOME / "weights/keypoints/apollo24.pkl"
        template = HOME / "models/official/pif/constants.py"
        self.template = read_template(template)
        src = Path(__file__)
        self.version = fingerprint(
            [
                self.path,
                template,
                src,
                src.with_name("geometry.py"),
                src.with_name("network.py"),
                HOME / "cache.py",
            ],
            "apollo24-cif-v1",
        )

    def load(self):
        self.model = ApolloCIF(self.path).to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict(self, batch):
        arr = np.stack(
            [np.asarray(view[1].resize((385, 385), Image.Resampling.BILINEAR)) for view in batch]
        )
        x = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).float().div_(255)
        x = (x - self.mean) / self.std
        raw = peaks(self.model(torch.cat((x, x.flip(3)), dim=0)))
        if not torch.isfinite(raw).all():
            raise ValueError("Invalid keypoint output")
        a, b = raw.cpu().numpy().reshape(2, len(batch), 24, 3)
        rows = []
        for p, q in zip(a, b):
            first = geometry(p, self.template)
            second = geometry(q, self.template)
            reliable = first["valid"] and second["valid"] and first["cls"] == second["cls"]
            rows.append(
                dict(
                    cls=first["cls"] if reliable else 0,
                    valid=bool(reliable),
                    original=first,
                    flip=second,
                )
            )
        return rows
