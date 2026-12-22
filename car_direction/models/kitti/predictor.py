"""Offline adapter for skhadem/3D-BoundingBox. Decode observation angle, not camera yaw."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models.vgg import cfgs, make_layers

from cache import fingerprint
from inventory import HOME


def head(intermediate, output):
    return nn.Sequential(
        nn.Linear(512 * 7 * 7, intermediate),
        nn.ReLU(inplace=True),
        nn.Dropout(),
        nn.Linear(intermediate, intermediate),
        nn.ReLU(inplace=True),
        nn.Dropout(),
        nn.Linear(intermediate, output),
    )


class MultiBin(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = make_layers(cfgs["E"], batch_norm=True)
        self.orientation = head(256, 4)
        self.confidence = head(256, 2)
        self.dimension = head(512, 3)

    def forward(self, x):
        feats = self.features(x).flatten(1)
        bins = self.confidence(feats).argmax(dim=1)
        vectors = self.orientation(feats).reshape(-1, 2, 2)
        p = vectors[torch.arange(len(bins), device=x.device), bins]
        alpha = torch.rad2deg(torch.atan2(p[:, 1], p[:, 0])) + 180 * bins - 90
        return alpha.remainder(360)


class Kitti:
    name = "kitti"

    def __init__(self, device, cfg):
        self.device = device
        self.path = HOME / "weights/kitti/model.pkl"
        self.version = fingerprint([self.path, HOME / "cache.py", Path(__file__)], "kitti-multibin-v1")

    def load(self):
        self.model = MultiBin()
        state = torch.load(self.path, map_location="cpu", weights_only=True)["model_state_dict"]
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict(self, batch):
        # Official Dataset.py normalizes OpenCV BGR directly, with ImageNet channel constants.
        arr = np.stack(
            [
                cv2.resize(np.asarray(im)[:, :, ::-1], (224, 224), interpolation=cv2.INTER_CUBIC)
                for row in batch
                for im in row
            ]
        )
        # Match the reference ToTensor + Normalize before moving contiguous NCHW to the GPU.
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().float().div_(255)
        return self.model(((x - self.mean) / self.std).to(self.device)).view(-1, 3).tolist()
