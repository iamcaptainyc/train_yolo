"""Independent sanity checks for CFV against reference car crops. Does not publish labels."""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
import yaml

from cache import run_model
from inventory import HOME, ROOT, load_dataset, scan, save, read_original
from models.cfv.retrieval import ReferenceCheck


def library(reference, blocked, workers):
    # Hold back calibration and check splits as well as all target files.
    data = load_dataset(reference)
    seen_ids = {tuple(rec["stamp"][:2]) for rec in blocked}
    candidates = scan(data, ["train"], reference=True, blocked=seen_ids)
    sizes = {r["stamp"][2] for r in candidates}

    def sha(r):
        with open(r["path"], "rb") as f:
            return hashlib.file_digest(f, "sha256").digest()

    result = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        seen = set(pool.map(sha, [r for r in blocked if r["stamp"][2] in sizes]))
        for rec, digest in zip(candidates, pool.map(sha, candidates)):
            if digest not in seen:
                seen.add(digest)
                cars = [c for c in rec["cars"] if c["short_px"] >= 16]
                if cars:
                    result.append({**rec, "cars": cars})
    print("Reference memory", len(result), Counter(c["old"] for r in result for c in r["cars"]))
    return result


def measure(records, out, threshold):
    cars = [c for r in records for c in r["cars"] if c["short_px"] >= 16]
    counts = Counter()
    correct = 0
    for car in cars:
        p = out[car["id"]]
        if p["count"] >= threshold:
            counts[p["cls"]] += 1
            correct += int(p["cls"] == car["old"])
    return dict(accepted=sum(counts.values()), correct=correct, counts=counts, total=len(cars))


def main(args):
    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    cfg = yaml.safe_load((HOME / "configs/fusion.yaml").read_text())
    source = json.loads((HOME / "cache/cars.json").read_text())
    fit, test = json.loads((HOME / "cache/reference.json").read_text())
    anchors = library(args.reference, source + fit + test, args.workers)
    model = ReferenceCheck(args.device, cfg, anchors, args.workers)
    datasets = [("validation", fit), ("heldout", test)]
    if args.source:
        datasets.append(("target", source))
    report = dict(version=model.version)
    for tag, records in datasets:
        for r in records:
            read_original(r)
        result = run_model(
            model, records, model.batch, args.workers, HOME / "cache/cfv_reference.sqlite"
        )
        report[tag] = {}
        for n in (0, 10, 11, 12, 13):
            row = measure(records, result, n)
            report[tag][n] = row
            rate = round(row["correct"] / max(1, row["accepted"]), 4)
            print(tag, n, row["accepted"], rate, dict(row["counts"]), flush=True)
        save(HOME / "reports/reference_match.json", report)
    print("Target rates, if present, are agreements with old labels only.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=ROOT / "yolo_datasets/merged-car")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--source", action="store_true")
    main(p.parse_args())
