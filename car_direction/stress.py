"""Assess small-object bias by resampling known reference vehicles in memory only."""

from collections import Counter
from io import BytesIO
import argparse
import json
import random

import cv2
from PIL import Image, ImageOps
import torch
import yaml

from adapters import make
from cache import views
from calibrate import metrics
from decision import ANGLES, CLASSES, summarize
from inventory import HOME, save


def sample(records, n, seed):
    candidates = {k: [] for k in CLASSES}
    for rec in records:
        with Image.open(rec["path"]) as im:
            w, h = im.size
        for car in rec["cars"]:
            if min(w * car["box"][2], h * car["box"][3]) >= 48:
                candidates[car["old"]].append((rec, car))
    rng = random.Random(seed)
    count = min(n, *map(len, candidates.values()))
    if not count:
        raise ValueError("Reference must contain cars with at least 48 px short side")
    return [pair for items in candidates.values() for pair in rng.sample(items, count)]


def resized(image, short):
    w, h = image.size
    ratio = short / min(w, h)
    resized = image.resize((round(w * ratio), round(h * ratio)), Image.Resampling.LANCZOS)
    buf = BytesIO()
    resized.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    with Image.open(buf) as compressed:
        rgb = compressed.convert("RGB")
    size = max(rgb.size)
    square = Image.new("RGB", (size, size), (127, 127, 127))
    square.paste(rgb, ((size - rgb.width) // 2, (size - rgb.height) // 2))
    return (rgb, square, ImageOps.mirror(rgb))


def check(name, device, cfg, records, per_class):
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    model = make(name, device, cfg)
    selected = sample(records, per_class, cfg["seed"])
    model.load()
    truth = [item["old"] for rec, item in selected]
    originals = [next(views(dict(rec, cars=[item])))[1] for rec, item in selected]
    result = dict(version=model.version, truth=truth, ids=[c["id"] for _, c in selected], by_size={})
    batch = cfg["batch"][name]
    for size in (0, 32, 20, 12, 6):
        entries = []
        for start in range(0, len(selected), batch):
            rows = originals[start : start + batch]
            if size:
                rows = [resized(views_[0], size) for views_ in rows]
            entries += model.predict(rows)
        if name == "keypoints":
            guess = [p["cls"] if p["valid"] else 0 for p in entries]
            stable = guess
        else:
            if size == 0:

                def score(z):
                    return metrics(truth, [summarize(p, z, cfg)["cls"] for p in entries])["macro_f1"]

                result["zero"] = max((0, 90, 180, 270), key=score)
            angles = [summarize(p, result["zero"], cfg) for p in entries]
            guess = [p["cls"] for p in angles]
            stable = [p["cls"] if p["status"] == "ok" else 0 for p in angles]
        stats = metrics(truth, guess)
        reliable = metrics(truth, stable)
        print(
            name,
            size,
            "n",
            len(entries),
            "ok",
            stats["correct"],
            "stable",
            reliable["accepted"],
            "stable correct",
            reliable["correct"],
            "predicted",
            dict(Counter(guess)),
            flush=True,
        )
        result["by_size"][str(size)] = dict(predictions=entries, all=stats, stable=reliable)
        save(HOME / f"reports/stress_{name}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=[*ANGLES, "keypoints"])
    p.add_argument("--per-class", type=int, default=150)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    data = json.loads((HOME / "cache/reference.json").read_text())[0]
    opts = yaml.safe_load((HOME / "configs/fusion.yaml").read_text())
    check(args.name, args.device, opts, data, args.per_class)
