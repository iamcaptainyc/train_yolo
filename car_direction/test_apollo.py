"""Apollo-24 offline checkpoint checks. Real-model tests require locally supplied files."""

import ast
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import torch

from inventory import HOME
from models.keypoints.network import ApolloCIF, peaks, read_network

WEIGHT = HOME / "weights/keypoints/apollo24.pkl"
CONSTANTS = HOME / "models/official/pif/constants.py"


class ApolloChecks(unittest.TestCase):
    def test_rejects_different_file_before_deserialization(self):
        (HOME / "tmp").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=HOME / "tmp") as td:
            p = Path(td) / "wrong.pkl"
            p.write_bytes(b"no checkpoint here")
            with self.assertRaisesRegex(ValueError, "digest"):
                read_network(p)

    @unittest.skipUnless(WEIGHT.is_file() and CONSTANTS.is_file(), "Requires the official Apollo-24 release")
    def test_official_cif_and_template_order(self):
        tree = ast.parse(CONSTANTS.read_text(encoding="utf8"))
        keys = next(
            ast.literal_eval(a.value)
            for a in tree.body
            if isinstance(a, ast.Assign) and getattr(a.targets[0], "id", "") == "CAR_KEYPOINTS_24"
        )
        meta = read_network(WEIGHT)._modules["head_nets"]._modules["0"].meta
        self.assertEqual(list(meta.keypoints), keys)
        self.assertEqual(len(keys), 24)
        self.assertEqual(meta.upsample_stride, 2)
        with torch.inference_mode():
            result = ApolloCIF(WEIGHT).eval()(torch.zeros(1, 3, 385, 385))
            self.assertEqual(tuple(result.shape), (1, 24, 5, 49, 49))
            self.assertTrue(torch.isfinite(peaks(result)).all())
