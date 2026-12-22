"""Conservative, per-instance fusion. Angles are folded after aligning each model's zero."""

import math
from collections import Counter
from statistics import median

CLASSES = {1: "car_head", 2: "car_tail", 3: "car_side"}
ANGLES = ("cfv", "kitti", "orient")


def angle_models(cfg):
    return ("cfv", "orient") if cfg.get("mode") == "pair" else ANGLES


def folded(degrees, zero):
    if not math.isfinite(degrees) or not math.isfinite(zero):
        raise ValueError("Non-finite angle")
    return abs((degrees - zero + 180) % 360 - 180)


def classify(a):
    return 1 if a <= 45 else 2 if a >= 135 else 3


def summarize(raw, zero, cfg):
    """Tight, padded and mirrored crops count as one vote. A mirror reverses azimuth sign."""
    strength = None
    if isinstance(raw, dict):
        strength = raw["strength"]
        if len(strength) != 3 or any(not math.isfinite(x) or x < 0 or x > 1.00001 for x in strength):
            raise ValueError("Invalid circular concentration")
        raw = raw["angles"]
    if len(raw) != 3:
        raise ValueError("Expected exactly three views")
    values = [folded(a, zero) for a in raw]
    mid = median(values)
    spread = max(values) - min(values)
    margin = min(abs(mid - t) for t in (45, 135))
    status = "ok"
    if strength is not None and min(strength) < cfg.get("orient_min_strength", 0.08):
        status = "diffuse"
    elif spread > cfg["tta_spread"]:
        status = "unstable"
    elif margin <= cfg["boundary"]:
        status = "boundary"
    return {
        "angle": round(mid, 3),
        "cls": classify(mid),
        "spread": round(spread, 3),
        "status": status,
    }


def fuse(original, raw, calibration, cfg, short_px=None):
    """Return output ID, eligibility, reason and the evidence used. Never average opposing angles."""
    if cfg.get("mode") == "five":
        from five import fuse_five

        return fuse_five(original, raw, calibration, cfg, short_px)
    if original not in CLASSES:
        raise ValueError("Only car rows can enter fusion")
    votes = {}
    for name in angle_models(cfg):
        model = calibration[name]
        view = summarize(raw[name], model["zero"], cfg)
        view["weight"] = model["weights"][str(view["cls"])]
        votes[name] = view
    stable = [v for v in votes.values() if v["status"] == "ok"]
    counts = Counter(v["cls"] for v in stable)

    def keep(reason):
        return original, False, reason, votes

    minimum = cfg.get("min_short_px", 0)
    if minimum and short_px is None:
        raise ValueError("Missing source box size")
    if short_px is not None and short_px < minimum:
        return keep("low_resolution")
    if cfg.get("mode") == "pair":
        # CFV reference matching replaces the biased raw CFV vote. They never count twice.
        nearest = raw["cfv_reference"]
        orientation = votes["orient"]
        if orientation["status"] != "ok":
            return keep("unsteady_orient")
        if nearest["count"] < cfg["reference_votes"]:
            return keep("insufficient_neighbors")
        if nearest["score"] < calibration["reference_score"][str(nearest["cls"])]:
            return keep("out_of_reference")
        if orientation["cls"] != nearest["cls"]:
            return keep("pair_conflict")
        return orientation["cls"], True, "pair_consensus", votes
    kp = raw["keypoints"]
    k = kp["cls"] if kp["valid"] and calibration["keypoints"]["enabled"] else None
    if not counts or max(counts.values()) < 2:
        return keep("split_or_uncertain")
    winner, count = counts.most_common(1)[0]
    supporters = [v for v in stable if v["cls"] == winner]
    angles = [v["angle"] for v in supporters]
    if max(angles) - min(angles) > cfg["model_spread"]:
        return keep("angle_disagreement")
    if k is not None and k != winner:
        return keep("keypoint_conflict")
    if count == 3:
        return winner, True, "unanimous", votes
    if k != winner:
        return keep("no_keypoint_support")
    supporting = sum(v["weight"] for v in supporters)
    total = sum(v["weight"] for v in votes.values())
    if supporting < cfg["min_weight_share"] * total:
        return keep("weak_agreement")
    return winner, True, "two_plus_keypoints", votes
