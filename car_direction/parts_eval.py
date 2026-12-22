"""Paired RealCars ablation on existing labeled validation and test sets only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from audit_changes import cached
from inventory import HOME, save
from part_report import report_md
from part_fusion import ARMS, GRILLE, direction_features, experiment, part_features
from realcar_parts import NAMES, SHA256, datasets, predict

OUT = HOME / "reports/parts_ab"


def collect(records, cal, parts, external):
    raw = cached(records, cal, external)
    imgs, ids, truth, legacy, features, meta = [], [], [], [], [], []
    for rec in records:
        for car in rec["cars"]:
            key = car["id"]
            row = {name: values[key] for name, values in raw.items()}
            old, x = direction_features(row, cal, car["short_px"])
            legacy.append(old)
            features.append(x)
            truth.append(car["old"])
            ids.append(key)
            imgs.append(rec["path"])
            meta.append(
                dict(
                    id=key,
                    image=rec["path"],
                    line=car["line"],
                    short_px=car["short_px"],
                    box=" ".join(map(str, car["box"])),
                )
            )
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicated car id")
    return dict(
        image=np.array(imgs),
        truth=np.array(truth),
        meta=meta,
        legacy=np.array(legacy),
        features=np.asarray(features),
        parts=part_features([parts[k] for k in ids]),
    )


def transition(truth, before, after):
    if before == after:
        return "unchanged_correct" if after == truth else "unchanged_wrong"
    if after == truth:
        return "fixed"
    return "regressed" if before == truth else "changed_wrong"


def compare(truth, before, after, images, bootstrap=False):
    if not len(truth):
        return None
    if not (truth.shape == before.shape == after.shape == images.shape) or any(
        not np.isin(a, [1, 2, 3]).all() for a in (truth, before, after)
    ):
        raise ValueError("Evaluation requires a prediction for every box")
    old = before == truth
    new = after == truth
    fixed = int((new & ~old).sum())
    regressed = int((old & ~new).sum())
    changed_wrong = int((~old & ~new & (before != after)).sum())
    row = dict(
        n=len(old),
        before=int(old.sum()),
        after=int(new.sum()),
        fixed=fixed,
        regressed=regressed,
        changed_wrong=changed_wrong,
        unchanged_wrong=int((~old & ~new & (before == after)).sum()),
        unchanged_correct=int((old & new).sum()),
        net=fixed - regressed,
    )
    if bootstrap:
        _, inv = np.unique(images, return_inverse=True)
        delta = np.bincount(inv, weights=new.astype(int) - old.astype(int))
        size = np.bincount(inv)
        rng = np.random.default_rng(2026)
        proportions = []
        for _ in range(20):
            idx = rng.integers(len(size), size=(250, len(size)))
            proportions.extend(delta[idx].sum(1) / size[idx].sum(1))
        row["ci95_pp"] = (100 * np.quantile(proportions, [0.025, 0.975])).tolist()
    return row


def describe(t, b, a, im):
    def subset(m):
        return compare(t[m], b[m], a[m], im[m])

    def confusion(p):
        return np.bincount(3 * (t - 1) + p - 1, minlength=9).reshape(3, 3).tolist()

    return dict(
        total=compare(t, b, a, im, True),
        classes=[subset(t == i) for i in (1, 2, 3)],
        cm_before=confusion(b),
        cm_after=confusion(a),
    )


def origins(external):
    if external is None or not (external / "manifest.csv").is_file():
        return {}
    with (external / "manifest.csv").open(encoding="utf-8-sig") as f:
        return {
            r["image"]: r["source_dataset"]
            for r in csv.DictReader(f)
            if r["split"] == "test"
        }


def summarize(data, outputs, origin):
    t, im, p = data["truth"], data["image"], data["parts"]
    grille = p[:, GRILLE, 0] > 0
    detected = p[:, :, 0].max(1) > 0
    short = np.array([m["short_px"] for m in data["meta"]])
    groups = {
        "short_lt16": short < 16,
        "short_16_31": (short >= 16) & (short < 32),
        "short_32_63": (short >= 32) & (short < 64),
        "short_ge64": short >= 64,
        "grille": grille,
        "no_parts": ~detected,
    }
    if origin:
        src = np.array([origin[Path(path).name] for path in im])
        for name in np.unique(src):
            groups[name] = src == name
    result = dict(
        images=len(set(im)),
        boxes=len(t),
        detected=int(detected.sum()),
        grille=int(grille.sum()),
        grille_truth=np.bincount(t[grille], minlength=4)[1:].tolist(),
    )
    for method, s in outputs.items():
        b, a = s["before"], s["all_parts"]
        if np.any(a[~detected] != b[~detected]) or np.any(
            s["grille"][~grille] != b[~grille]
        ):
            raise ValueError("A box changed without part evidence")
        result[method] = {arm: describe(t, b, s[arm], im) for arm in ARMS}
        result[method]["add_grille_last"] = describe(t, s["without_grille"], a, im)
        result[method]["groups"] = {
            k: compare(t[g], b[g], a[g], im[g]) for k, g in groups.items()
        }
    return result


def write_csv(key, data, outputs, origin):
    with (OUT / f"{key}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        for i, meta in enumerate(data["meta"]):
            t = data["truth"][i]
            row = dict(
                **meta, source=origin.get(Path(meta["image"]).name, key), truth=t
            )
            for method, s in outputs.items():
                row.update({f"{method}_{arm}": int(v[i]) for arm, v in s.items()})
                row[method + "_change"] = transition(
                    t, s["before"][i], s["all_parts"][i]
                )
            for name, part in zip(NAMES, data["parts"][i]):
                row[name] = round(float(part[0]), 6)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


def main(args):
    splits = datasets(args.external)
    cal = json.loads((HOME / "reports/calibration_five.json").read_text())
    if (cal["split"], cal["held_out_split"]) != ("val", "test"):
        raise ValueError(
            "The five-model calibration must use val for fitting and test for evaluation"
        )
    root = Path(cal["reference"]).resolve()
    if any(
        not Path(r["path"]).absolute().is_relative_to(root)
        for k in ("val", "test")
        for r in splits[k]
    ):
        raise ValueError(
            "Five-model reference changed. Refresh the reference and calibration caches first."
        )
    if args.external and (
        args.external.resolve() == root or not args.external.is_dir()
    ):
        raise ValueError("Use a separate external dataset directory")
    version, parts = predict(splits, args.device, args.batch)
    sets = {
        k: collect(records, cal, parts, k == "external")
        for k, records in splits.items()
    }
    val = sets.pop("val")
    inputs = {
        k: {a: v[a] for a in ("features", "legacy", "parts")} for k, v in sets.items()
    }
    results, model = experiment(val, inputs)
    report = dict(
        weight_sha256=SHA256,
        cache_version=version,
        reference=cal["reference"],
        model_versions=cal["models"],
        val_images=len(set(val["image"])),
        val_boxes=len(val["truth"]),
        external=str(args.external) if args.external else None,
        sets={},
    )
    OUT.mkdir(exist_ok=True, parents=True)
    for key, data in sets.items():
        origin = origins(args.external) if key == "external" else {}
        info = summarize(data, results[key], origin)
        report["sets"][key] = info
        write_csv(key, data, results[key], origin)
        print(
            key,
            info["boxes"],
            "parts",
            info["detected"],
            "grille",
            info["grille"],
            info["grille_truth"],
        )
        for method in ("legacy", "angular"):
            for arm in ARMS:
                d = info[method][arm]["total"]
                print(
                    method,
                    arm,
                    *[
                        d[k]
                        for k in (
                            "before",
                            "after",
                            "fixed",
                            "regressed",
                            "changed_wrong",
                        )
                    ],
                )
            print(
                "classes",
                [
                    (z["n"], z["before"], z["after"], z["fixed"], z["regressed"])
                    if z
                    else None
                    for z in info[method]["all_parts"]["classes"]
                ],
            )
    save(OUT / "fit.json", model)
    save(OUT / "summary.json", report)
    report_md(report, OUT)
    print("Done", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--external", type=Path, help="Additional labeled dataset root (test only)"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=24)
    main(parser.parse_args())
