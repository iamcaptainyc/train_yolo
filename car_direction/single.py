"""Prepare one independent per-box cache without publishing any labels."""

import sys
import json
import yaml
import torch
import cv2
from collections import Counter
from inventory import HOME, save, read_original
from cache import run_model
from adapters import make
from decision import summarize, classify, folded
from calibrate import metrics

if __name__ == "__main__":
    name = sys.argv[1]
    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    cfg = yaml.safe_load((HOME / "configs/fusion.yaml").read_text())
    m = make(name, "cuda:0", cfg)
    fit, test = json.loads((HOME / "cache/reference.json").read_text())
    source = json.loads((HOME / "cache/cars.json").read_text())
    for label, records in [("val", fit), ("test", test), ("source", source)]:
        if label == "source" and "--reference-only" in sys.argv:
            break
        print(label, name, m.version, flush=True)
        for rec in records:
            read_original(rec)
        out = run_model(m, records, cfg["batch"][name], 4, HOME / "cache" / (name + ".sqlite"))
        cars = [car for rec in records for car in rec["cars"]]
        if name == "keypoints":
            print(
                metrics(
                    [c["old"] for c in cars],
                    [out[c["id"]]["cls"] if out[c["id"]]["valid"] else 0 for c in cars],
                )
            )
            continue
        for zero in [0] if label == "source" else (0, 90, 180, 270):
            stats = [summarize(out[c["id"]], zero, cfg) for c in cars]
            report = metrics([c["old"] for c in cars], [s["cls"] for s in stats])
            print(
                label,
                zero,
                round(report["macro_f1"], 4),
                report["correct"],
                report["total"],
                dict(Counter(v["status"] for v in stats)),
                flush=True,
            )
            if name == "cfv" and zero == 0:
                print(
                    "raw agreement", sum(classify(folded(out[c["id"]][0], 0)) == c["old"] for c in cars)
                )
                save(HOME / f"reports/{label}_{name}.json", report)
