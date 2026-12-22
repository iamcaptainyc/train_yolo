"""Eight-way DINOv3 vehicle viewpoint inference. Local, pinned artifacts only."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from cache import fingerprint
from inventory import HOME
from .loader import ANGLES, DIGESTS, check_files, encoder, settings

EXPECTED = {
    **DIGESTS,
    "adapter/head_best.pt": "0a0e59f1061b1a4193a2726bcacfbe3d809e5fe6f581a6684c4e0f2eabf82a63",
}


def pixels(images, device):
    # Match torchvision Resize((224,224)), ToTensor and ImageNet Normalize from the release.
    array = np.stack([np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR)) for im in images])
    x = torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((x - mean) / std).to(device)


class DinoV3:
    name = "dinov3"

    def __init__(self, device, cfg):
        self.device = device
        self.root = HOME / "weights/dinov3"
        check_files(self.root, EXPECTED)
        settings(self.root)
        src = Path(__file__)
        self.version = fingerprint(
            [src, src.with_name("loader.py"), HOME / "cache.py"],
            "dinov3-viewpoint-v1:" + json.dumps(EXPECTED, sort_keys=True),
        )

    def load(self):
        self.model = encoder(self.root, self.device)
        state = torch.load(self.root / "adapter/head_best.pt", map_location="cpu", weights_only=True)
        self.head = nn.Linear(1024, 8)
        self.head.load_state_dict(state["head"], strict=True)
        self.head = self.head.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def predict(self, batch):
        images = [image for group in batch for image in group]
        if len(images) != 3 * len(batch):
            raise ValueError("Expected tight, padded and mirrored views")
        features = self.model(pixel_values=pixels(images, self.device)).pooler_output
        probs = self.head(features).softmax(dim=-1)
        if not torch.isfinite(probs).all():
            raise ValueError("Non-finite DINOv3 output")
        return [
            dict(directions=list(ANGLES), probabilities=views)
            for views in probs.reshape(len(batch), 3, 8).tolist()
        ]
