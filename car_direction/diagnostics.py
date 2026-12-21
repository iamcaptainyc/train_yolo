"""Distribution checks for the existing labels before any automatic revision."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json

from PIL import Image

from inventory import HOME, read_original, rows, save
from decision import CLASSES


def frame(record):
    with Image.open(record["path"]) as im:
        w, h = im.size
    labels = [c for _, c, _ in rows(read_original(record))]
    span = [min(w * car["box"][2], h * car["box"][3]) for car in record["cars"]]
    return labels, span


def describe(data):
    spans = (0, 8, 16, 32, 64, 128)
    bins, splits = defaultdict(Counter), defaultdict(Counter)
    others = Counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for rec, (labels, short) in zip(data, pool.map(frame, data)):
            s = splits[rec["split"]]
            s["images"] += 1
            s["cars"] += len(short)
            s["other"] += len(labels) - len(short)
            s["multi_car"] += int(len(short) > 1)
            s["mixed"] += int(len(labels) > len(short))
            others.update(c for c in labels if c not in CLASSES)
            for c, side in zip(rec["cars"], short):
                bins[max(i for i in spans if side >= i)][CLASSES[c["old"]]] += 1
    return dict(splits=splits, other=others, pixel_bins=dict(sorted(bins.items())))


if __name__ == "__main__":
    source = json.loads((HOME / "cache/cars.json").read_text())
    fit, check = json.loads((HOME / "cache/reference.json").read_text())
    report = {k: describe(data) for k, data in [("source", source), ("fit", fit), ("check", check)]}
    print(json.dumps(report["source"]), flush=True)
    save(HOME / "reports/before.json", report)
