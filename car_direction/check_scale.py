"""Independent size sensitivity check. Predictions are diagnostics only, never source labels."""

from collections import Counter
import gc
import json
from pathlib import Path
import argparse

import cv2
import torch

from adapters import make
from cache import views
from check_reference import library
from decision import fuse, folded, classify
from inventory import HOME, save
from models.cfv.retrieval import ReferenceCheck
from stress import resized, sample


def main(device, per_class):
    torch.set_num_threads(4)
    cv2.setNumThreads(0)
    calibration = json.loads((HOME / "reports/calibration_pair.json").read_text())
    cfg = calibration["settings"]
    records = json.loads((HOME / "cache/cars.json").read_text())
    val, check = json.loads((HOME / "cache/reference.json").read_text())
    anchors = library(Path(calibration["reference"]), records + val + check, 4)
    chosen = sample(check, per_class, cfg["seed"])
    truth = [car["old"] for rec, car in chosen]
    original = [next(views({**rec, "cars": [car]}))[1] for rec, car in chosen]
    sizes = [0, 32, 20, 12, 6]
    predictions = {s: [{} for _ in chosen] for s in sizes}
    for name in ("cfv", "cfv_reference", "orient"):
        model = (
            ReferenceCheck(device, cfg, anchors, 4)
            if name == "cfv_reference"
            else make(name, device, cfg)
        )
        if model.version != calibration["models"][name]:
            raise ValueError(f"Model changed since calibration: {name}")
        model.load()
        batch = cfg["batch"][name]
        for side in sizes:
            for start in range(0, len(chosen), batch):
                chunk = original[start : start + batch]
                if side:
                    chunk = [resized(x[0], side) for x in chunk]
                answers = model.predict(chunk)
                if len(answers) != len(chunk):
                    raise ValueError("Incomplete predictions")
                for i, row in enumerate(answers, start):
                    predictions[side][i][name] = row
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(name, "done", flush=True)
    report = {}
    for s, preds in predictions.items():
        baseline = [classify(folded(p["cfv"][0], 0)) for p in preds]
        result = [
            fuse(old, p, calibration["fit"], cfg, s or car["short_px"])
            for old, p, (_, car) in zip(truth, preds, chosen)
        ]
        st = dict(
            total=len(preds),
            accepted=sum(x[1] for x in result),
            correct=sum(new == old and ok for old, (new, ok, _, _) in zip(truth, result)),
            old_correct=sum(a == b for a, b in zip(baseline, truth)),
            old_counts=Counter(baseline),
        )
        report[str(s) if s else "original"] = st
        print(s, st)
    save(HOME / "reports/scale_check_pair.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--per-class", type=int, default=120)
    args = parser.parse_args()
    main(args.device, args.per_class)
