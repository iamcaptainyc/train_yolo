"""Read-only evaluation of a frozen ensemble on a separate, optionally source-tagged test split."""

import argparse
from collections import defaultdict
import csv
import gc
import hashlib
import json
from pathlib import Path

import cv2
import torch

from adapters import make
from cache import run_model
from calibrate import metrics
from check_reference import library
from decision import fuse, classify, folded
from inventory import HOME, load_dataset, scan, save
from models.cfv.retrieval import ReferenceCheck


def disjoint(query, blocked):
    def digest(record):
        with open(record["path"], "rb") as f:
            return hashlib.file_digest(f, "sha256").digest()

    sizes = {r["stamp"][2] for r in query}
    occupied = {digest(r) for r in blocked if r["stamp"][2] in sizes}
    result = []
    for rec in query:
        sig = digest(rec)
        if sig not in occupied:
            result.append(rec)
            occupied.add(sig)
    return result


def main(args):
    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    calibrated = json.loads((HOME / f"reports/calibration_{args.mode}.json").read_text())
    cfg = calibrated["settings"]
    source = json.loads((HOME / "cache/cars.json").read_text())
    fit, test = json.loads((HOME / "cache/reference.json").read_text())
    anchors = library(Path(calibrated["reference"]), source + fit + test, 4)
    examples = scan(load_dataset(args.dataset), ["test"], reference=True)
    rows = disjoint(examples, source + fit + test + anchors)
    if not rows:
        raise ValueError("No independent test images")
    origins = {}
    manifest = args.dataset / "manifest.csv"
    if manifest.is_file():
        with manifest.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("split") == "test" and "image" in row and row.get("source_dataset"):
                    origins[row["image"]] = row["source_dataset"]
    scores = {}
    names = ("cfv", "cfv_reference", "orient")
    if args.mode == "five":
        from five import CACHES

        names = CACHES
    for name in names:
        obj = (
            ReferenceCheck(args.device, cfg, anchors, 4)
            if name == "cfv_reference"
            else make(name, args.device, cfg)
        )
        if obj.version != calibrated["models"][name]:
            raise ValueError(f"Inconsistent network {name}")
        scores[name] = run_model(obj, rows, cfg["batch"][name], 4, HOME / f"cache/external_{name}.sqlite")
        del obj
        gc.collect()
        torch.cuda.empty_cache()
    groups = defaultdict(list)
    for rec in rows:
        for car in rec["cars"]:
            raw = {k: sc[car["id"]] for k, sc in scores.items()}
            final, ok, _, _ = fuse(car["old"], raw, calibrated["fit"], cfg, car["short_px"])
            old = classify(folded(raw["cfv"][0], 0))
            row = (car["old"], old, final if ok else 0, final if ok else old)
            groups["all"].append(row)
            if origins:
                groups[origins.get(Path(rec["path"]).name, "unspecified")].append(row)
    out = {}
    for group, entries in groups.items():
        truth, base, accepted, reviewed = zip(*entries)
        out[group] = dict(
            baseline=metrics(truth, base),
            accepted_only=metrics(truth, accepted),
            reviewed=metrics(truth, reviewed),
        )
        print(
            group,
            len(truth),
            out[group]["baseline"]["correct"],
            out[group]["accepted_only"]["accepted"],
            out[group]["accepted_only"]["correct"],
            out[group]["reviewed"]["correct"],
            flush=True,
        )
    save(
        HOME / f"reports/external_{args.mode}.json",
        dict(dataset=str(args.dataset), images=len(rows), excluded=len(examples) - len(rows), groups=out),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=["pair", "five"], default="pair")
    main(parser.parse_args())
