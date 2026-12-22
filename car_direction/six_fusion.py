"""Offline six-model scoring. No imports of torch or model loading on cache hits."""

from contextlib import closing, ExitStack
import gc
import json
import math
import os
import sqlite3

from adapters import make
from cache import fill
from inventory import HOME
from realcar_parts import NAMES, SHA256
from vote_six import VOTERS, ballots, features, select

PROFILE = HOME / "configs/six.json"
CHUNK = 768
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
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _reader(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def _infer(name, cfg, device, batch, path, records, missing):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
    )
    import cv2
    import torch

    cv2.setNumThreads(0)
    torch.set_num_threads(4)
    model = make(name, device, cfg)
    # Persist under the deployed cache key only for the verified equivalent adapter.
    if model.name != name or model.version != cfg["signatures"][name]:
        raise ValueError(f"{name}: unexpected model, code or weight version")
    size = min(batch, cfg["batch"].get(name, batch))
    fill(model, records, missing, cfg["versions"][name], path, size)
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def _ensure(name, cfg, path, ids, records, device, batch, verify_only):
    missing = set(ids)
    if path.is_file():
        with _reader(path) as db:
            sql = "SELECT id FROM predictions WHERE version=?"
            missing.difference_update(
                k for (k,) in db.execute(sql, (cfg["versions"][name],))
            )
    if not missing:
        return
    if verify_only:
        raise ValueError(f"Missing {len(missing)} cached {name} predictions in {path}")
    print(f"{name}: inferring {len(missing)}/{len(ids)} uncached boxes", flush=True)
    _infer(name, cfg, device, batch, path, records, missing)


def _batch(db, version, keys):
    placeholders = ",".join("?" for _ in keys)
    items = db.execute(
        f"SELECT id,payload FROM predictions WHERE version=? AND id IN ({placeholders})",
        (version, *keys),
    )
    rows = dict(items)
    if len(rows) != len(keys):
        raise ValueError("Incomplete inference cache")
    return [json.loads(rows[k]) for k in keys]


def _score(ids, data, cfg):
    x = features(data, cfg["zero"])
    parts = data["realcars800"]
    fit = cfg["voting"]
    votes, weights = ballots(x, fit)
    five, base, _ = select(votes[:, :5], weights[:, :5])
    new, final, weight = select(votes, weights)
    out = {}
    for i, k in enumerate(ids):
        top = NAMES[int(max(parts[i], key=lambda v: v[1])[0])] if parts[i] else ""
        out[k] = (
            int(five[i]),
            int(new[i]),
            final[i].tolist(),
            base[i].tolist(),
            len(parts[i]),
            top,
            votes[i].tolist(),
            weight[i].tolist(),
            max(
                (c for idx, c, *_ in parts[i] if NAMES[int(idx)] == "Grille"),
                default=0.0,
            ),
        )
    return out


def run_six(
    records, minimum, device, batch, verify_only=False, cache_dir=HOME / "cache"
):
    if batch < 1 or not math.isfinite(minimum) or minimum < 0:
        raise ValueError(
            "Expected a positive batch and a nonnegative minimum short side"
        )
    filtered = retained(records, minimum)
    ids = [c["id"] for r in filtered for c in r["cars"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate car IDs")
    cfg = read_json(PROFILE)
    versions, fit = cfg["versions"], cfg["voting"]
    required = {*VOTERS[:-1], "cfv_reference", "realcars800"}
    if (
        set(versions) != required
        or set(cfg["signatures"]) != required
        or set(fit) != set(VOTERS)
    ):
        raise ValueError("Invalid six-vote profile")
    info = dict(
        part_version=versions["realcars800"],
        part_sha256=SHA256,
        models={n: v for n, v in versions.items() if n != "realcars800"},
        voting={
            name: {k: v for k, v in values.items() if k != "coef"}
            for name, values in fit.items()
        },
    )
    if not ids:
        return {}, info
    if not verify_only:
        cache_dir.mkdir(parents=True, exist_ok=True)
    files = {name: cache_dir / f"{name}.sqlite" for name in versions}
    for name, path in files.items():
        _ensure(name, cfg, path, ids, filtered, device, batch, verify_only)
    result = {}
    with ExitStack() as stack:
        dbs = {n: stack.enter_context(_reader(p)) for n, p in files.items()}
        for start in range(0, len(ids), CHUNK):
            keys = ids[start : start + CHUNK]
            data = {n: _batch(db, versions[n], keys) for n, db in dbs.items()}
            result.update(_score(keys, data, cfg))
    return result, info
