"""Strictly offline loading for happyinhappy's eight-view LoRA and the exact ViT-L/16 base."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

BASE = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
LABELS = ("front", "front_3q_a", "side_a", "rear_3q_a", "rear", "rear_3q_b", "side_b", "front_3q_b")
ANGLES = (0, 45, 90, 135, 180, 135, 90, 45)
DIGESTS = {
    "adapter/label_map.json": "4e540cb219558d0b4a63b0ef1edd1bea8090b68ec15349d56a63800b8e213923",
    "adapter/lora_best/adapter_model.safetensors": "9478a87f362aced316b06ae951ee693fd864f26ea5a4d7eecba3295b8602a7c3",
    "adapter/lora_best/adapter_config.json": "3afd39b0a36dae79e4ed5813eab4043760ef3fcfc90cdbb0645a13e635487e02",
    "backbone/model.safetensors": "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
    "backbone/config.json": "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5",
    "backbone/preprocessor_config.json": "960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7",
}


def check_files(root, expected):
    for path, digest in expected.items():
        with (root / path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected DINOv3 file digest for {path}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def settings(root):
    label_map = read_json(root / "adapter/label_map.json")
    if tuple(label_map["classes"]) != LABELS or label_map["img"] != 224 or label_map["backbone"] != BASE:
        raise ValueError("Incompatible DINOv3 viewpoint label map")
    lora = read_json(root / "adapter/lora_best/adapter_config.json")
    if (
        lora["base_model_name_or_path"] != BASE
        or lora["r"] != 8
        or lora["lora_alpha"] != 16
        or set(lora["target_modules"]) != {"q_proj", "v_proj"}
        or lora["bias"] != "none"
        or any(
            lora.get(k) for k in ("fan_in_fan_out", "use_dora", "use_rslora", "rank_pattern", "alpha_pattern")
        )
    ):
        raise ValueError("Unexpected LoRA architecture")
    return lora


@torch.no_grad()
def merge_adapter(model, weights, lora):
    """Exact inference-time LoRA update W + alpha/r * (B @ A), on q/v in all 24 layers."""
    targets = {f"model.layer.{i}.attention.{kind}_proj" for i in range(24) for kind in ("q", "v")}
    files = {f"base_model.model.{name}.lora_{suffix}.weight" for name in targets for suffix in ("A", "B")}
    if set(weights) != files:
        raise ValueError("Missing or extra DINOv3 viewpoint tensors")
    for name in sorted(targets):
        source = "base_model.model." + name
        a, b = (weights[f"{source}.lora_{suffix}.weight"] for suffix in ("A", "B"))
        layer = model.get_submodule(name)
        if a.shape != (8, 1024) or b.shape != (1024, 8) or layer.weight.shape != (1024, 1024):
            raise ValueError(f"Unexpected LoRA tensor shape for {name}")
        w = layer.weight
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Non-finite LoRA tensors")
        merged = torch.addmm(w, b.to(w), a.to(w), alpha=lora["lora_alpha"] / lora["r"])
        layer.weight = torch.nn.Parameter(merged, requires_grad=False)
    return model


def encoder(root, device):
    from transformers import DINOv3ViTModel

    lora = settings(root)
    model, info = DINOv3ViTModel.from_pretrained(
        str(root / "backbone"),
        local_files_only=True,
        use_safetensors=True,
        output_loading_info=True,
        dtype=torch.float32,
    )
    bad = {
        k: info[k]
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if info.get(k)
    }
    if bad:
        raise ValueError(f"Incomplete DINOv3 base loading: {bad}")
    model = model.to(device).eval().requires_grad_(False)
    weights = load_file(str(root / "adapter/lora_best/adapter_model.safetensors"))
    return merge_adapter(model, weights, lora)
