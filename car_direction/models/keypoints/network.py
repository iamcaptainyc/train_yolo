"""Extract Apollo-24 CIF inference with no use of arbitrary checkpoint Python code."""

import hashlib
import math

import torch
from torch import nn
import torch.nn.functional as F


class UnusedArray:
    """Discard old NumPy metadata without invoking NumPy constructors or array rebuilds."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def read_network(path):
    # Rebuild only tensors. Legacy module records are inert, the operators below are explicit.
    with open(path, "rb") as file:
        if (
            hashlib.file_digest(file, "sha256").hexdigest()
            != "8b1f211ca2dd01d86138cb885c2e63f742bc8cb066216ba65c92bf28da2b37f2"
        ):
            raise ValueError("Unexpected Apollo-24 checkpoint digest")
    mapping = []
    for identifier in torch.serialization.get_unsafe_globals_in_checkpoint(path):
        if identifier in {"numpy.core.multiarray._reconstruct", "numpy.ndarray", "numpy.dtype"}:
            mapping.append((UnusedArray, identifier))
            continue
        if not identifier.startswith(("torch.nn.modules.", "openpifpaf.", "torchvision.models.")):
            raise ValueError(f"Unexpected name in Apollo snapshot: {identifier}")
        name = identifier.rsplit(".", 1)[-1]
        mapping.append((type(name, (), {}), identifier))
    with torch.serialization.safe_globals(mapping):
        saved = torch.load(path, map_location="cpu", weights_only=True)
    return saved["model"]


class ShufflePair(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x):
        if self.a is None:
            y, z = x.chunk(2, dim=1)
        else:
            y, z = self.a(x), x
        return torch.channel_shuffle(torch.cat((y, self.b(z)), dim=1), 2)


def layer(obj):
    if obj is None:
        return None
    typ = type(obj).__name__
    mods = obj._modules
    if typ == "Sequential":
        return nn.Sequential(*(layer(m) for m in mods.values()))
    if typ in ("InvertedResidualK", "InvertedResidual"):
        return ShufflePair(layer(mods.get("branch1")), layer(mods["branch2"]))
    if typ in ("ShuffleNetV2K", "ShuffleNetV2K16"):
        return nn.Sequential(
            *(layer(mods[name]) for name in ("input_block", "stage2", "stage3", "stage4", "conv5"))
        )
    if typ == "Conv2d":
        conv = nn.Conv2d(
            obj.in_channels,
            obj.out_channels,
            obj.kernel_size,
            stride=obj.stride,
            padding=obj.padding,
            dilation=obj.dilation,
            groups=obj.groups,
            bias=obj._parameters.get("bias") is not None,
        )
        conv.load_state_dict({k: v for k, v in obj._parameters.items() if v is not None})
        return conv
    if typ == "BatchNorm2d":
        bn = nn.BatchNorm2d(
            obj.num_features,
            eps=obj.eps,
            affine=obj.affine,
            track_running_stats=obj.track_running_stats,
        )
        bn.load_state_dict({k: v for k, v in {**obj._parameters, **obj._buffers}.items() if v is not None})
        return bn
    if typ == "ReLU":
        return nn.ReLU()
    if typ == "LeakyReLU":
        return nn.LeakyReLU(obj.negative_slope)
    if typ == "SiLU":
        return nn.SiLU()
    if typ in ("Identity", "Dropout", "Dropout2d"):
        return nn.Identity()
    raise ValueError(f"Unsupported OpenPifPaf layer {typ}")


class ApolloCIF(nn.Module):
    def __init__(self, path):
        super().__init__()
        model = read_network(path)
        trunk = model._modules["base_net"]
        self.base = layer(trunk)
        heads = model._modules["head_nets"]
        first = heads._modules["0"]
        if type(first).__name__ not in ("CompositeField3", "CompositeFieldFused"):
            raise ValueError(f"Unsupported CIF head {type(first).__name__}")
        self.head = layer(first._modules["conv"])
        scale = math.isqrt(self.head.out_channels // (24 * 5))
        if not scale or self.head.out_channels != 24 * 5 * scale * scale:
            raise ValueError("Expected 24 five-channel composite fields")
        self.scale = scale

    def forward(self, x):
        y = self.head(self.base(x))
        if self.scale > 1:
            y = F.pixel_shuffle(y, self.scale)
            start, end = (self.scale - 1) // 2, self.scale // 2
            y = y[:, :, start : y.shape[-2] - end, start : y.shape[-1] - end]
        b, _, h, w = y.shape
        return y.reshape(b, 24, 5, h, w)


def peaks(fields):
    # Leave low-confidence joints absent. Keep only the cluster around the strongest CIF seed.
    b, joints, _, h, w = fields.shape
    flat = fields.flatten(3)
    logits, indices = torch.topk(flat[:, :, 0], min(12, h * w), dim=-1)
    confidence = logits.sigmoid()
    dx, dy = torch.gather(flat[:, :, 1:3], 3, indices.unsqueeze(2).expand(-1, -1, 2, -1)).unbind(2)
    u = (indices % w + dx) / (w - 1)
    v = (indices // w + dy) / (h - 1)
    close = (u - u[:, :, :1]).square() + (v - v[:, :, :1]).square() < 0.06**2
    weights = confidence.square() * close
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-10)
    return torch.stack(((weights * u).sum(-1), (weights * v).sum(-1), confidence[:, :, 0]), -1)
