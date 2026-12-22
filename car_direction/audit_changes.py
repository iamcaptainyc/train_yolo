"""Measure actual corrections and regressions against reference labels, without new GPU calls."""

from collections import Counter
from contextlib import closing
import argparse
from pathlib import Path
import json
import sqlite3

from inventory import HOME, load_dataset, scan, save
from decision import classify, folded, fuse
from calibrate import metrics


def cached(rows, cal, external):
    ids = {c["id"] for r in rows for c in r["cars"]}
    results = {}
    for name, version in cal["models"].items():
        path = HOME / "cache" / (("external_" if external else "") + name + ".sqlite")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            results[name] = {
                i: json.loads(payload)
                for i, payload in db.execute("SELECT id,payload FROM predictions WHERE version=?", (version,))
                if i in ids
            }
    return results


def compare(rows, cal, external):
    out = cached(rows, cal, external)
    reasons = Counter()
    outcomes = Counter()
    before, after, correct, selected = [], [], [], []
    errors = []
    for rec in rows:
        for car in rec["cars"]:
            if not all(car["id"] in data for data in out.values()):
                if external:
                    outcomes["not_scored"] += 1
                    continue
                raise RuntimeError(f"Missing cached prediction {car['id']}")
            raw = {name: scores[car["id"]] for name, scores in out.items()}
            truth = car["old"]
            prior = classify(folded(raw["cfv"][0], 0))
            new, ok, reason, votes = fuse(prior, raw, cal["fit"], cal["settings"], car["short_px"])
            reasons[reason] += 1
            if new == prior:
                key = "unchanged_correct" if new == truth else "unchanged_incorrect"
            elif new == truth:
                key = "fixed"
            elif prior == truth:
                key = "regressed"
            else:
                key = "changed_but_incorrect"
            outcomes[key] += 1
            if ok and new != truth:
                errors.append(
                    dict(
                        image=Path(rec["path"]).name,
                        line=car["line"],
                        short=round(car["short_px"], 1),
                        prior=prior,
                        truth=truth,
                        new=new,
                        result=key,
                        reference=raw["cfv_reference"],
                        angle=votes["orient"],
                    )
                )
            before.append(prior)
            after.append(new)
            correct.append(truth)
            selected.append(new if ok else 0)
    return dict(
        counts=outcomes,
        before=metrics(correct, before),
        after=metrics(correct, after),
        accepted=metrics(correct, selected),
        accepted_errors=errors,
        reasons=reasons,
    )


def main(args):
    cal = json.loads((HOME / f"reports/calibration_{args.mode}.json").read_text())
    fit, test = json.loads((HOME / "cache/reference.json").read_text())
    report = {"calibration": compare(fit, cal, False), "held_out": compare(test, cal, False)}
    if args.external:
        records = scan(load_dataset(args.external), ["test"], reference=True)
        report["external"] = compare(records, cal, True)
    for k, r in report.items():
        print(k, r["before"]["correct"], r["after"]["correct"], r["before"]["total"], dict(r["counts"]))
    save(HOME / f"reports/changes_{args.mode}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external", type=Path)
    p.add_argument("--mode", choices=["pair", "five"], default="pair")
    main(p.parse_args())
