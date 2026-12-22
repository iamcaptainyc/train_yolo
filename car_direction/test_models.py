"""Fast inference contract checks. Do not require weight files or a GPU."""

import unittest

import numpy as np
import torch

from inventory import HOME
from models.orient.network import SingleView, rotate, rotary_grid
from models.orient.predictor import circular
from decision import summarize
from models.keypoints.geometry import geometry, read_template
from models.keypoints.network import peaks
from models.kitti.predictor import MultiBin


class ModelChecks(unittest.TestCase):
    def test_kitti_bgr_and_memory_order(self):
        import cv2
        from PIL import Image
        from torchvision import transforms
        from models.kitti.predictor import Kitti

        model = Kitti.__new__(Kitti)
        model.device = "cpu"
        model.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        model.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        frame = np.arange(31 * 72 * 3, dtype=np.uint8).reshape(31, 72, 3)
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        fixed = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_CUBIC)
        recipe = transforms.Compose(
            [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        )
        expected = recipe(fixed)

        def compare(x):
            self.assertTrue(x.is_contiguous())
            torch.testing.assert_close(x, expected.expand(3, -1, -1, -1), rtol=0, atol=0)
            return x.new_zeros(3)

        model.model = compare
        self.assertEqual(model.predict([[Image.fromarray(frame)] * 3]), [[0.0, 0.0, 0.0]])

    def test_kitti_observation_angle(self):
        model = MultiBin.__new__(MultiBin)
        torch.nn.Module.__init__(model)
        model.features = torch.nn.Identity()
        model.orientation = lambda x: x[:, :4]
        model.confidence = lambda x: x[:, 4:]
        data = torch.tensor([[1.0, 0, 0, 0, 1, 0], [0.0, 0, 1, 0, 0, 1], [0.0, 1, 0, 0, 1, 0]])
        self.assertEqual(model(data).tolist(), [270.0, 90.0, 0.0])

    def test_circular_angles_and_ambiguous_views(self):
        logits = torch.full((2, 360), -20.0)
        logits[0, 1] = logits[0, 359] = 1.0
        logits[1, 0] = logits[1, 180] = 1.0
        angles, mass = circular(logits, 3)
        self.assertLess(abs((angles[0].item() + 180) % 360 - 180), 0.001)
        self.assertGreater(mass[0].item(), 0.99)
        self.assertLess(mass[1].item(), 0.001)
        self.assertEqual(
            summarize(
                dict(angles=[180, 180, 180], strength=[0.9, 0.02, 0.85]),
                0,
                dict(tta_spread=20, boundary=5),
            )["status"],
            "diffuse",
        )

    def test_rotary_identity_and_norm(self):
        x = torch.randn(2, 16, 11, 64)
        grid = rotary_grid(3, 2, "cpu", torch.float32)
        y = rotate(x, grid)
        torch.testing.assert_close(y[:, :, :5], x[:, :, :5])
        torch.testing.assert_close(x.norm(dim=-1), y.norm(dim=-1))
        with torch.device("meta"):
            self.assertEqual(len(SingleView(1370).state_dict()), 1224)

    def test_cif_offsets(self):
        t = torch.zeros(2, 24, 5, 17, 17)
        t[:, :, 0] = -20
        t[:, :, 0, 10, 4] = 18
        t[:, :, 1, 10, 4], t[:, :, 2, 10, 4] = 0.5, -0.5
        result = peaks(t)
        torch.testing.assert_close(result[0, 0], torch.tensor([4.5 / 16, 9.5 / 16, 1.0]))
        self.assertEqual(list(result.shape), [2, 24, 3])

    @unittest.skipUnless((HOME / "models/official/pif/constants.py").exists(), "Apollo reference required")
    def test_apollo_landmarks(self):
        t = read_template(HOME / "models/official/pif/constants.py")
        x, y, z = t.T
        for u, visible, direction in [
            (x, [0, 1, 2, 3, 4, 5], 1),
            (-x, [10, 11, 12, 13, 14, 15, 20, 21], 2),
            (z, [1, 6, 7, 8, 9, 10, 12, 22], 3),
        ]:
            scores = np.zeros(24)
            scores[visible] = 0.9
            obs = np.stack([0.55 + u * 0.08, 0.70 - y * 0.08, scores], axis=-1)
            guess = geometry(obs, t)
            self.assertEqual(guess["cls"], direction)
            self.assertTrue(guess["valid"])
        self.assertFalse(geometry(np.zeros((24, 3)), t)["valid"])
