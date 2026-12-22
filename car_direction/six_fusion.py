"""Apply per-model weighted votes only to retained COCO car boxes."""

import json
import math
import sqlite3
from contextlib import closing


from audit_changes import cached
from inventory import HOME, read_original
from vote_six import ballots, features, fit_votes, select
from realcar_parts import CACHE, NAMES, SHA256, RealCars, predict

EVAL = HOME / "reports/parts_ab"
FIVE = HOME / "reports/calibration_five.json"
TOLERANCE = 1e-9


def eligible(short_px, minimum=16.0):
    """Allow for 12-decimal YOLO normalization of integer-width COCO boxes."""
    if (
        not math.isfinite(short_px)
        or short_px <= 0
        or not math.isfinite(minimum)
        or minimum < 0
    ):
        raise ValueError("Invalid pixel length")
    return short_px >= minimum - TOLERANCE


def retained(records, minimum):
    result = []
    for rec in records:
        keep = [c for c in rec["cars"] if eligible(c["short_px"], minimum)]
        if keep:
            result.append(dict(rec, cars=keep))
    if not result:
        raise ValueError("No car boxes meet the minimum short side")
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_parts(keys, version):
    with closing(sqlite3.connect(CACHE.as_uri() + "?mode=ro", uri=True)) as db:
        return {
            k: json.loads(payload)
            for k, payload in db.execute(
                "SELECT id,payload FROM predictions WHERE version=?", (version,)
            )
            if k in keys
        }


def inputs(records, cal, parts, external=False):
    ids = [c["id"] for rec in records for c in rec["cars"]]
    if len(set(ids)) != len(ids) or set(parts) != set(ids):
        raise ValueError("Duplicate IDs or missing part predictions")
    data = cached(records, cal, external)
    for name, values in data.items():
        if len(values) != len(ids):
            raise ValueError(
                f"Incomplete {name} cache: {len(values)}/{len(ids)}. Refresh model predictions first."
            )
    raw = [{m: values[k] for m, values in data.items()} for k in ids]
    return ids, features(raw, cal, [parts[k] for k in ids])


def calibration(cal, version):
    val = read_json(HOME / "cache/reference.json")[0]
    for r in val:
        if r["split"] != "val":
            raise ValueError("Expected validation records")
        read_original(r)
    parts = read_parts({c["id"] for r in val for c in r["cars"]}, version)
    _, x = inputs(val, cal, parts)
    truth = [c["old"] for r in val for c in r["cars"]]
    images = [r["path"] for r in val for _ in r["cars"]]
    return fit_votes(x, truth, images)


def apply(records, cal, fit, parts, external=False):
    ids, x = inputs(records, cal, parts, external)
    votes, weights = ballots(x, fit)
    five, base, _ = select(votes[:, :5], weights[:, :5])
    new, final, weight = select(votes, weights)
    out = {}
    for i, k in enumerate(ids):
        top = NAMES[int(max(parts[k], key=lambda v: v[1])[0])] if parts[k] else ""
        out[k] = (
            int(five[i]),
            int(new[i]),
            final[i].tolist(),
            base[i].tolist(),
            len(parts[k]),
            top,
            votes[i].tolist(),
            weight[i].tolist(),
            max(
                (c for idx, c, *_ in parts[k] if NAMES[int(idx)] == "Grille"),
                default=0.0,
            ),
        )
    return out


def run_six(records, minimum, device, batch, verify_only=False):
    filtered = retained(records, minimum)
    report = read_json(EVAL / "summary.json")
    cal = read_json(FIVE)
    version = RealCars(device).version
    if (
        report["model_versions"] != cal["models"]
        or report["cache_version"] != version
        or report["weight_sha256"] != SHA256
        or cal["split"] != "val"
    ):
        raise ValueError("Incompatible model versions or validation split")
    fit = calibration(cal, version)
    if verify_only:
        parts = read_parts({c["id"] for r in filtered for c in r["cars"]}, version)
    else:
        _, parts = predict({"retained": filtered}, device, batch)
    result = apply(filtered, cal, fit, parts)
    info = dict(
        part_version=version,
        part_sha256=SHA256,
        models=cal["models"],
        voting={
            name: {k: v for k, v in values.items() if k != "coef"}
            for name, values in fit.items()
        },
    )
    return result, info
