"""Reusable per-crop inference cache. No implicit network access or model downloads."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
from math import ceil, floor
from pathlib import Path
import sqlite3

from PIL import Image, ImageOps
from tqdm import tqdm

from inventory import stamp


def fingerprint(paths, signature):
    digest = hashlib.sha256(signature.encode())
    for p in paths:
        with Path(p).open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def views(record):
    """Use actual bbox crops for the native view and square padding for the second view."""
    image = Path(record["path"])
    if stamp(image) != tuple(record["stamp"]):
        raise ValueError(f"Image changed: {image}")
    with Image.open(image) as src:
        rgb = src.convert("RGB")
    width, height = rgb.size
    for item in record["cars"]:
        x, y, w, h = item["box"]
        left = max(0, floor((x - w / 2) * width))
        top = max(0, floor((y - h / 2) * height))
        right = min(width, ceil((x + w / 2) * width))
        bottom = min(height, ceil((y + h / 2) * height))
        crop = rgb.crop((left, top, right, bottom))
        span = max(crop.size)
        if min(crop.size) < 1:
            raise ValueError(f"Empty crop: {image} line {item['line']}")
        square = Image.new("RGB", (span, span), (127, 127, 127))
        square.paste(crop, ((span - crop.width) // 2, (span - crop.height) // 2))
        yield item["id"], (crop, square, ImageOps.mirror(crop))


def batch_views(record):
    return list(views(record))


def fill(model, records, missing, version, path, batch, workers=4):
    """Store only missing predictions. Each successful batch survives interruption."""
    remaining = [
        {**r, "cars": cars}
        for r in records
        if (cars := [c for c in r["cars"] if c["id"] in missing])
    ]
    model.load()
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS predictions("
            "version TEXT, id TEXT, payload TEXT, PRIMARY KEY(version,id))"
        )
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            tqdm(
                total=len(missing), desc=model.name, unit="car", mininterval=10
            ) as bar,
        ):
            pending = []

            def flush():
                if not pending:
                    return
                answers = model.predict([items for key, items in pending])
                if len(answers) != len(pending):
                    raise RuntimeError(f"Prediction count mismatch: {model.name}")
                with db:
                    db.executemany(
                        "INSERT INTO predictions VALUES(?,?,?)",
                        [
                            (version, key, json.dumps(answer, allow_nan=False))
                            for (key, _), answer in zip(pending, answers)
                        ],
                    )
                bar.update(len(pending))
                pending.clear()

            for start in range(0, len(remaining), workers * 4):
                for pairs in pool.map(
                    batch_views, remaining[start : start + workers * 4]
                ):
                    for pair in pairs:
                        pending.append(pair)
                        if len(pending) >= batch:
                            flush()
            flush()
