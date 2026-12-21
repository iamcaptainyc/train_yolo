"""Use distinct, content-disjoint splits for calibration and evaluation."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from collections import Counter

from inventory import load_dataset, scan


def reference_split(folder, items, a="val", b="test"):
    data = load_dataset(folder)
    excluded = {tuple(r["stamp"][:2]) for r in items}
    splits = [scan(data, [s], reference=True, blocked=excluded) for s in (a, b)]
    sizes = {r["stamp"][2] for records in splits for r in records}

    def digest(r):
        with open(r["path"], "rb") as file:
            return sha256(file.read()).digest()

    with ThreadPoolExecutor(max_workers=8) as pool:
        seen = set(pool.map(digest, [r for r in items if r["stamp"][2] in sizes]))
        result = []
        for records in splits:
            accepted = []
            for rec, h in zip(records, pool.map(digest, records)):
                if h not in seen:
                    accepted.append(rec)
                    seen.add(h)
            print(
                "Reference",
                len(accepted),
                "excluded exact copies",
                len(records) - len(accepted),
                Counter(car["old"] for r in accepted for car in r["cars"]),
                flush=True,
            )
            if not accepted:
                raise ValueError("Need two populated, distinct reference splits")
            result.append(accepted)
    return result


if __name__ == "__main__":
    from inventory import HOME, ROOT, save
    import json

    fit, test = reference_split(
        ROOT / "yolo_datasets/merged-car", json.loads((HOME / "cache/cars.json").read_text())
    )
    save(HOME / "cache/reference.json", [fit, test])
