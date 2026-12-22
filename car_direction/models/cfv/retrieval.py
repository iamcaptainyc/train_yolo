"""Check a CFV feature against labeled examples. This is never another model vote."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from cache import fingerprint
from inventory import HOME
from models.cfv.predictor import CFV


class ReferenceCheck:
    name = "cfv_reference"

    def __init__(self, device, cfg):
        self.encoder = CFV(device, cfg)
        self.device = device
        self.file = HOME / "weights/cfv/reference.pt"
        self.labels = HOME / "weights/cfv/groups.json"
        self.expected = cfg["versions"][self.name]
        self.version = fingerprint(
            [Path(__file__), self.file, self.labels], self.encoder.version
        )

    @torch.inference_mode()
    def features(self, images):
        a = np.stack([cv2.resize(np.asarray(im), (224, 224)) for im in images])
        t = torch.from_numpy(a).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = self.encoder.engine.model.backbone.features(t).mean(dim=(2, 3))
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite features")
        return x

    @torch.inference_mode()
    def load(self):
        self.encoder.load()
        saved = torch.load(self.file, weights_only=True, map_location="cpu")
        if saved["version"] != self.expected:
            raise ValueError("Wrong CFV reference library")
        labels = json.loads(self.labels.read_text())
        self.n_images = len(labels)
        self.classes = torch.tensor(
            [c for row in labels for c in row], device=self.device
        )
        self.groups = torch.repeat_interleave(
            torch.tensor(list(map(len, labels))), output_size=len(self.classes)
        ).to(self.device)
        bank = saved["features"].to(self.device)
        if self.classes.numel() != len(bank) or self.n_images < 13:
            raise ValueError("Incomplete car reference library")
        self.mean = bank.mean(dim=(0, 1))
        self.orig, self.mirror = F.normalize(bank - self.mean, dim=-1).unbind(1)

    @torch.inference_mode()
    def predict(self, batch):
        raw = self.features([im for row in batch for im in (row[0], row[2])])
        a, b = F.normalize(raw.reshape(-1, 2, 768) - self.mean, dim=-1).unbind(1)
        sim = torch.maximum(
            (a @ self.orig.T + b @ self.mirror.T) * 0.5,
            (a @ self.mirror.T + b @ self.orig.T) * 0.5,
        )
        # Keep the strongest match from each independent image, even in crowded traffic.
        ids = self.groups.expand(len(batch), -1)
        best = sim.new_full((len(batch), self.n_images), -2.0)
        best.scatter_reduce_(1, ids, sim, reduce="amax")
        best_score, indices = best.topk(13, dim=1)
        loc = torch.arange(sim.shape[1], device=self.device).expand(len(batch), -1)
        loc = torch.where(sim == best.gather(1, ids), loc, sim.shape[1])
        pick = torch.full_like(best, sim.shape[1], dtype=torch.long)
        pick.scatter_reduce_(1, ids, loc, reduce="amin")
        classes = self.classes[pick.gather(1, indices)]
        counts = F.one_hot(classes, num_classes=4).sum(1)
        votes, label = counts.max(dim=1)
        return [
            dict(cls=k, count=n, score=round(d, 4))
            for k, n, d in zip(
                label.tolist(), votes.tolist(), best_score.mean(1).tolist()
            )
        ]
