"""Align each model to the camera's front and fit class reliability on reference images."""

from collections import Counter

from decision import CLASSES, summarize, fuse, angle_models


def metrics(truth, guess):
    matrix = Counter(zip(truth, guess))
    counts = Counter(truth)
    predicted = Counter(guess)
    f1 = []
    result = {}
    for c in CLASSES:
        correct = matrix[c, c]
        result[str(c)] = dict(
            count=counts[c],
            predicted=predicted[c],
            correct=correct,
            precision=correct / max(1, predicted[c]),
            recall=correct / max(1, counts[c]),
        )
        f1.append(2 * correct / max(1, counts[c] + predicted[c]))
    return dict(
        classes=result,
        macro_f1=sum(f1) / len(f1),
        accepted=sum(bool(x) for x in guess),
        correct=sum(matrix[c, c] for c in CLASSES),
        flipped=matrix[1, 2] + matrix[2, 1],
        total=len(truth),
    )


def estimate_zero(name, truth, predictions, cfg):
    # All cardinal possibilities are tried on the calibration fold only.
    # Horizontal mirroring reverses the sign without changing the folded angle.
    scores = []
    for zero in (0, 90, 180, 270):
        estimates = [summarize(item[name], zero, cfg)["cls"] for item in predictions]
        scores.append((metrics(truth, estimates), zero))
    scores.sort(key=lambda p: p[0]["macro_f1"], reverse=True)
    best, offset = scores[0]
    if best["macro_f1"] < cfg["min_f1"] or best["macro_f1"] - scores[1][0]["macro_f1"] < cfg["min_gap"]:
        raise ValueError(
            f"Unreliable angle convention for {name}: "
            f"{[(x, round(v['macro_f1'], 3)) for v, x in scores]}"
        )
    # Shrink noisy class-specific precision towards a neutral prior.
    weights = {
        cid: (row["correct"] + 1) / (row["predicted"] + 2) for cid, row in best["classes"].items()
    }
    return dict(
        zero=offset,
        weights=weights,
        reference=best,
        alternatives={str(x): p["macro_f1"] for p, x in scores},
    )


def evaluate(records, get, config, calibrated=None):
    data = [(car["old"], get(car["id"])) for item in records for car in item["cars"]]
    truth, preds = zip(*data)
    if min(Counter(truth)[c] for c in CLASSES) < config["min_ref_class"]:
        raise ValueError(f"Insufficient reference examples: {dict(Counter(truth))}")
    pair = config.get("mode") == "pair"
    if not pair:
        keys = [r["keypoints"]["cls"] if r["keypoints"]["valid"] else 0 for r in preds]
        kstat = metrics(truth, keys)
    if calibrated is None:
        result = {m: estimate_zero(m, truth, preds, config) for m in angle_models(config)}
        if pair:
            scores = {}
            for cid in CLASSES:
                group = sorted(
                    p["cfv_reference"]["score"]
                    for old, p in data
                    if old == cid == p["cfv_reference"]["cls"]
                    and p["cfv_reference"]["count"] >= config["reference_votes"]
                )
                if len(group) < config["min_ref_class"]:
                    raise ValueError(f"Not enough reliable reference matches for {cid}")
                scores[str(cid)] = group[int(0.05 * len(group))]
            result["reference_score"] = scores
            return result
        accepted = kstat["accepted"]
        result["keypoints"] = dict(
            reference=kstat,
            enabled=(
                accepted >= config["min_ref_class"]
                and kstat["correct"] / max(1, accepted) >= config["min_kp_precision"]
            ),
        )
        return result
    report = {}
    for m in angle_models(config):
        raw = [summarize(p[m], calibrated[m]["zero"], config) for p in preds]
        report[m] = metrics(truth, [v["cls"] for v in raw])
    if pair:
        ref = [p["cfv_reference"] for p in preds]
        report["cfv_reference"] = metrics(
            truth,
            [
                x["cls"]
                if x["count"] >= config["reference_votes"]
                and x["score"] >= calibrated["reference_score"][str(x["cls"])]
                else 0
                for x in ref
            ],
        )
    else:
        report["keypoints"] = kstat
    cars = [car for rec in records for car in rec["cars"]]
    decisions = [
        fuse(old, p, calibrated, config, car.get("short_px")) for (old, p), car in zip(data, cars)
    ]
    # A rejected vote cannot score as correct by inheriting reference labels.
    report["accepted_only"] = metrics(truth, [new if ok else 0 for new, ok, _, _ in decisions])
    return report
