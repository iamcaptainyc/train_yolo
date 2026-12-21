"""Read the original YOLO manifests and key each eligible car by file and source line."""

import codecs
import hashlib
import json
from pathlib import Path
import re
import sys

from PIL import Image
from tqdm import tqdm
import yaml

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
sys.path.insert(0, str(ROOT))
from merge_yolo_ids import images_for, label_for, load_dataset, validate_label

from decision import CLASSES

SPLITS = ("train", "val", "test")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(path.suffix + ".tmp")
    part.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    part.replace(path)


def rows(raw):
    for no, line in enumerate(raw.removeprefix(codecs.BOM_UTF8).splitlines(), 1):
        if line.strip():
            cid, *coords = line.split()
            yield no, int(cid), [float(x) for x in coords]


def rewrite(raw, updates):
    """Change only the ID token. Preserve BOM, whitespace, coordinates and original line endings."""
    prefix = codecs.BOM_UTF8 if raw.startswith(codecs.BOM_UTF8) else b""
    lines = raw[len(prefix) :].splitlines(keepends=True)
    for i, (old, new) in updates.items():
        if old not in CLASSES or new not in CLASSES or i < 1 or i > len(lines):
            raise ValueError("Updates must be limited to existing car rows")
        match = re.match(rb"[ \t]*(\d+)(?=\s)", lines[i - 1])
        if not match or int(match[1]) != old:
            raise ValueError(f"Unexpected car ID on source line {i}")
        if new != old:
            start, end = match.span(1)
            lines[i - 1] = lines[i - 1][:start] + str(new).encode("ascii") + lines[i - 1][end:]
    return prefix + b"".join(lines)


def stamp(path):
    st = path.stat()
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def inspect_source(source):
    data = load_dataset(source)
    expected = yaml.safe_load((ROOT / "configs/coco_sentry46.yaml").read_text(encoding="utf8"))["names"]
    if data["names"] != expected or len(expected) != 46:
        raise ValueError("Source must have the exact 46-class ID table")
    return data


def scan(dataset, splits, reference=False, blocked=None):
    ids = {k: v for k, v in dataset["names"].items() if v in CLASSES.values()}
    if len(ids) != 3 or len(set(ids.values())) != 3:
        raise ValueError(f"Need one class for each of {list(CLASSES.values())}")
    targets = {k: next(i for i, target in CLASSES.items() if name == target) for k, name in ids.items()}
    seen, used_names, entries = {}, set(), []
    for split in splits:
        for image in tqdm(images_for(dataset, split), desc=f"Scan {split}", mininterval=10):
            raw, counts = validate_label(label_for(image), dataset)
            if not set(targets).intersection(counts):
                continue
            key = split, image.stem
            fileinfo = stamp(image)
            identity = fileinfo[:2]
            if blocked and identity in blocked:
                continue
            if identity in seen:
                if reference:
                    continue
                if seen[identity] != split:
                    raise ValueError(f"Input hardlink shared across splits: {image}")
            if key in used_names and not reference:
                raise ValueError(f"Output name collision: {key}")
            seen[identity] = split
            used_names.add(key)
            digest = sha(raw)
            uid = sha(json.dumps([str(image), fileinfo, digest]).encode())
            cars = [
                {"line": i, "old": targets[c], "box": box, "id": f"{uid}:{i}"}
                for i, c, box in rows(raw)
                if c in targets
            ]
            with Image.open(image) as im:
                width, height = im.size
            for car in cars:
                car["short_px"] = min(width * car["box"][2], height * car["box"][3])
            entries.append(
                dict(path=str(image), split=split, stamp=fileinfo, sha=digest, cars=cars, uid=uid)
            )
    return entries


def read_original(rec):
    image = Path(rec["path"])
    raw = label_for(image).read_bytes()
    if list(stamp(image)) != list(rec["stamp"]) or sha(raw) != rec["sha"]:
        raise ValueError(f"Source changed during processing: {image}")
    return raw
