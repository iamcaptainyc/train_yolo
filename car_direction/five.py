"""Offline, per-box consensus. Only the calibration split sets reliability weights."""

from collections import Counter
import math
from statistics import fmean

from calibrate import estimate_zero, evaluate, metrics
from decision import CLASSES, summarize

MODELS = ("cfv", "kitti", "orient", "dinov3", "keypoints")
# The second entry is a feature lookup from the same CFV backbone, never a sixth vote.
CACHES = ("cfv", "cfv_reference", *MODELS[1:])


def discrete(raw, cfg):
    """Fold left/right. Diagonal views straddle a 45 or 135 degree boundary."""
    directions = raw["directions"]
    views = raw["probabilities"]
    if sorted(directions) != [0, 45, 45, 90, 90, 135, 135, 180] or len(views) != 3:
        raise ValueError("Expected three eight-way vehicle views")
    folded = []
    for view in views:
        if (
            len(view) != 8
            or not all(math.isfinite(x) and 0 <= x <= 1 for x in view)
            or abs(sum(view) - 1) > 1e-4
        ):
            raise ValueError("Invalid viewpoint probabilities")
        mass = Counter()
        for angle, probability in zip(directions, view):
            mass[angle] += probability
        folded.append(
            (
                mass[0] + 0.5 * mass[45],
                mass[180] + 0.5 * mass[135],
                mass[90] + 0.5 * (mass[45] + mass[135]),
            )
        )
    probs = list(map(fmean, zip(*folded)))
    best, second, _ = sorted(range(3), key=probs.__getitem__, reverse=True)
    margin = probs[best] - probs[second]
    status = "ok"
    if probs[best] < cfg["dino_probability"] or margin < cfg["dino_margin"]:
        status = "diagonal_or_weak"
    elif any(max(v) - v[best] > cfg["dino_margin"] for v in folded):
        status = "unstable"
    return dict(cls=best + 1, score=round(probs[best], 5), margin=round(margin, 5), status=status)


def observations(raw, cal, cfg):
    missing = [n for n in CACHES if n not in raw]
    if missing:
        raise ValueError(f"Five-model inference incomplete: {missing}")
    near = raw["cfv_reference"]
    cid = near["cls"]
    if cid not in CLASSES or not 1 <= near["count"] <= 13 or not math.isfinite(near["score"]):
        raise ValueError("Invalid CFV reference result")
    ok = near["count"] >= cfg["reference_votes"] and near["score"] >= cal["reference_score"][str(cid)]
    angle = summarize(raw["cfv"], cal["cfv"]["zero"], cfg)
    # CFV's regressor has a strong rear bias on low-resolution crops. Keep it for diagnostics.
    votes = {
        "cfv": dict(
            cls=cid,
            angle=angle["angle"],
            raw_cls=angle["cls"],
            count=near["count"],
            score=near["score"],
            status="ok" if ok else "insufficient_neighbors",
        )
    }
    for m in ("kitti", "orient"):
        votes[m] = summarize(raw[m], cal[m]["zero"], cfg)
    votes["dinov3"] = discrete(raw["dinov3"], cfg)
    kp = raw["keypoints"]
    if kp["valid"] and kp["cls"] not in CLASSES:
        raise ValueError("Invalid landmark direction")
    votes["keypoints"] = dict(
        cls=kp["cls"] if kp["valid"] else 0,
        status="ok" if kp["valid"] else "insufficient_landmarks",
    )
    return votes


def weighted(votes, cal):
    for m, v in votes.items():
        weight = cal["voting"][m]["weights"].get(str(v["cls"]), 0)
        v["weight"] = weight
        if v["status"] == "ok" and not weight:
            v["status"] = "low_calibration_precision"
    return votes


def fuse_five(original, raw, cal, cfg, short_px):
    if original not in CLASSES:
        raise ValueError("Only car rows can enter fusion")
    votes = weighted(observations(raw, cal, cfg), cal)

    def keep(why):
        return original, False, why, votes

    if short_px is None or not math.isfinite(short_px) or short_px <= 0:
        raise ValueError("Invalid source box size")
    if short_px < cfg["min_short_px"]:
        return keep("low_resolution")
    active = {m: v for m, v in votes.items() if v["status"] == "ok"}
    counts = Counter(v["cls"] for v in active.values())
    if max(counts.values(), default=0) < 3:
        return keep("split_or_uncertain")
    winner, count = counts.most_common(1)[0]
    if "keypoints" in active and active["keypoints"]["cls"] != winner:
        return keep("keypoint_conflict")
    other_end = {1: 2, 2: 1}.get(winner)
    if other_end and counts[other_end]:
        return keep("opposite_end_conflict")
    inliers = {m: v for m, v in active.items() if v["cls"] == winner}
    angles = [v["angle"] for m, v in inliers.items() if m in ("kitti", "orient")]
    if not angles:
        return keep("no_stable_angle")
    if max(angles) - min(angles) > cfg["model_spread"]:
        return keep("angle_disagreement")
    total = sum(v["weight"] for v in active.values())
    if sum(v["weight"] for v in inliers.values()) < cfg["five_min_share"] * total:
        return keep("weak_agreement")
    return winner, True, f"consensus_{count}", votes


def evaluate_five(records, get, cfg, calibrated=None):
    cars = [c for row in records for c in row["cars"]]
    truth = [c["old"] for c in cars]
    preds = [get(c["id"]) for c in cars]
    if min(Counter(truth)[c] for c in CLASSES) < cfg["min_ref_class"]:
        raise ValueError("Insufficient reference examples")
    if calibrated is None:
        cal = evaluate(records, get, dict(cfg, mode="pair"))
        cal["kitti"] = estimate_zero("kitti", truth, preds, cfg)
        cal["voting"] = {}
        observations_fit = [observations(p, cal, cfg) for p in preds]
        for m in MODELS:
            stats = metrics(
                truth,
                [row[m]["cls"] if row[m]["status"] == "ok" else 0 for row in observations_fit],
            )
            minimum = cfg["min_kp_precision"] if m == "keypoints" else cfg["five_class_precision"]
            weights = {
                k: (s["correct"] + 1) / (s["predicted"] + 2)
                for k, s in stats["classes"].items()
                if s["predicted"] >= cfg["min_ref_class"] and s["precision"] >= minimum
            }
            if not weights:
                raise ValueError(f"No reliable class on calibration split for {m}: {stats}")
            cal["voting"][m] = dict(weights=weights, eligible=stats)
        return cal
    decisions = [fuse_five(c["old"], p, calibrated, cfg, c["short_px"]) for c, p in zip(cars, preds)]
    report = {}
    for m in MODELS:
        votes = [d[3][m] for d in decisions]
        report[m] = metrics(truth, [v["cls"] if v["status"] == "ok" else 0 for v in votes])
    report["accepted_only"] = metrics(truth, [new if ok else 0 for new, ok, _, _ in decisions])
    return report
