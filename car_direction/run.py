"""Offline car-direction review for a 46-class YOLO dataset."""

from collections import Counter
import argparse
import gc
import json
import os
from pathlib import Path
from reference import reference_split

from filelock import FileLock
import yaml

from inventory import HOME, ROOT, SPLITS, inspect_source, scan, save
from decision import ANGLES
from calibrate import evaluate
from publish import publish
from cache import run_model

DATA = ROOT / "yolo_datasets"


def run(args):
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    cfg["mode"] = args.mode
    if args.output is None:
        suffix = "" if args.mode == "ensemble" else "_" + args.mode
        args.output = DATA / ("coco_car_direction" + suffix)
    dataset = inspect_source(args.source)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    if args.output.resolve().parent != DATA.resolve():
        raise ValueError("Final output must be a new directory under yolo_datasets")
    records = scan(dataset, SPLITS)
    if not records:
        raise ValueError("No images with car IDs 1, 2 or 3")
    counts = Counter(car["old"] for rec in records for car in rec["cars"])
    summary = dict(
        images=len(records),
        cars=sum(counts.values()),
        classes=counts,
        splits=Counter(r["split"] for r in records),
    )
    print(summary, flush=True)
    save(HOME / "reports/inventory.json", summary)
    save(HOME / "cache/cars.json", records)
    if args.inventory_only:
        return
    fit, test = reference_split(args.reference, records, args.ref_split, args.check_split)
    print(f"Reference: {len(fit)} calibration, {len(test)} held out", flush=True)
    save(HOME / "cache/reference.json", [fit, test])
    if args.prepare:
        return
    from adapters import make
    import torch
    import cv2

    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    models = {}
    signatures = {}

    if args.mode in ("pair", "five"):
        from check_reference import library
        from models.cfv.retrieval import ReferenceCheck

        if "train" in (args.ref_split, args.check_split):
            raise ValueError("This mode requires a separate reference training split")
        anchors = library(args.reference, records + fit + test, args.workers)
        names = ("cfv", "cfv_reference", "orient")
        if args.mode == "five":
            from five import CACHES

            names = CACHES
    else:
        names = (*ANGLES, "keypoints")

    def infer(items):
        for name in names:
            if name == "cfv_reference":
                obj = ReferenceCheck(args.device, cfg, anchors, args.workers)
            else:
                obj = make(name, args.device, cfg)
            if name in signatures and obj.version != signatures[name]:
                raise ValueError(f"Model changed during run: {name}")
            signatures[name] = obj.version
            results = run_model(
                obj, items, cfg["batch"][name], args.workers, HOME / "cache" / (name + ".sqlite")
            )
            models[name] = results
            del obj
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def lookup(key):
        return {name: results[key] for name, results in models.items()}

    infer(fit + test)
    score = evaluate
    if args.mode == "five":
        from five import evaluate_five

        score = evaluate_five
    calibration = score(fit, lookup, cfg)
    quality = score(test, lookup, cfg, calibration)
    details = "calibration.json" if args.mode == "ensemble" else f"calibration_{args.mode}.json"
    save(
        HOME / "reports" / details,
        dict(
            reference=str(args.reference),
            split=args.ref_split,
            held_out_split=args.check_split,
            models=signatures,
            fit=calibration,
            held_out=quality,
            settings=cfg,
        ),
    )
    print(json.dumps(quality, ensure_ascii=False), flush=True)
    if args.calibrate_only:
        return
    accepted = quality["accepted_only"]
    if not accepted["accepted"] or accepted["correct"] / accepted["accepted"] < cfg["min_precision"]:
        raise ValueError(f"Reference precision below configured target. See reports/{details}")
    if args.mode in ("pair", "five") and (
        accepted["accepted"] < 100
        or accepted["correct"] / accepted["accepted"] < 0.95
        or any(
            r["predicted"] < cfg["min_ref_class"] or r["precision"] < 0.90
            for r in accepted["classes"].values()
        )
    ):
        raise ValueError("Too few accurate decisions to publish the selected check")
    infer(records)
    cfg["signatures"] = signatures
    cfg["reference"] = str(args.reference)
    cfg["validation_split"] = args.check_split
    publish(records, dataset, args.output, lookup, calibration, cfg, quality)
    from verify import verify

    audit = verify(args.source, args.output)
    save(
        HOME
        / (
            "reports/independent_audit_five.json" if args.mode == "five" else "reports/independent_audit.json"
        ),
        audit,
    )
    print("Independent audit", audit["result"], dict(audit["totals"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA / "coco_animals_vehicles_obstacles")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=["ensemble", "pair", "five"], default="ensemble")
    parser.add_argument("--config", type=Path, default=HOME / "configs/fusion.yaml")
    parser.add_argument("--reference", type=Path, default=DATA / "merged-car")
    parser.add_argument("--check-split", choices=SPLITS, default="test")
    parser.add_argument("--ref-split", choices=SPLITS, default="val")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory-only", action="store_true")
    mode.add_argument(
        "--prepare", action="store_true", help="Cache car and calibration records without inference"
    )
    mode.add_argument("--calibrate-only", action="store_true")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TORCH_HOME"] = str(HOME / "cache/torch")
    with FileLock(str(HOME / ".run.lock"), timeout=0):
        run(args)
