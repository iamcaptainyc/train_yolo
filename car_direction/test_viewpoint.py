"""Offline verification of the DINOv3 crop pipeline and its released class ordering."""

import unittest
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms as T

from inventory import HOME
from models.dinov3.loader import ANGLES, LABELS, check_files, merge_adapter, settings
from models.dinov3.predictor import EXPECTED, pixels

ROOT = HOME / "weights/dinov3"


class Viewpoint(unittest.TestCase):
    def test_preprocessing_against_torchvision(self):
        crop = Image.fromarray(np.arange(27 * 58 * 3, dtype="uint8").reshape(27, 58, 3))
        views = [crop, ImageOps.pad(crop, (58, 58)), ImageOps.mirror(crop)]
        release = T.Compose(
            [T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        expected = torch.stack([release(im) for im in views])
        torch.testing.assert_close(pixels(views, "cpu"), expected, rtol=0, atol=0)

    def test_eight_view_direction_order(self):
        mapping = dict(zip(LABELS, ANGLES))
        self.assertEqual(mapping["front"], 0)
        self.assertEqual(mapping["rear"], 180)
        for suffix in ("a", "b"):
            self.assertEqual(mapping[f"front_3q_{suffix}"], 45)
            self.assertEqual(mapping[f"rear_3q_{suffix}"], 135)
            self.assertEqual(mapping[f"side_{suffix}"], 90)

    def test_reject_incomplete_adapter(self):
        with self.assertRaisesRegex(ValueError, "Missing or extra"):
            merge_adapter(None, {}, dict(r=8, lora_alpha=16))

    @unittest.skipUnless(all((ROOT / k).is_file() for k in EXPECTED), "Requires DINOv3 weights")
    def test_pinned_artifacts_and_head(self):
        check_files(ROOT, EXPECTED)
        self.assertEqual(settings(ROOT)["r"], 8)
        head = torch.load(ROOT / "adapter/head_best.pt", map_location="cpu", weights_only=True)["head"]
        self.assertEqual(tuple(head["weight"].shape), (8, 1024))
        self.assertEqual(tuple(head["bias"].shape), (8,))
