"""Independent byte, pixel-size, manifest and inference checks for the COCO export."""

import codecs
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from pathlib import Path
import re
import os

from PIL import Image
from tqdm import tqdm
import yaml

from inventory import SPLITS, images_for, inspect_source, read_original
from six_fusion import read_json
from vote_six import VOTERS


def check(ok, where):
    if not ok:
        raise ValueError(f"Six-model export verification failed: {where}")


def verify(records, source, output, stage, names, minimum, predictions, model):
    report = read_json(stage / "report.json")
    check(
        report["source"] == str(source)
        and report["output"] == str(output)
        and report["min_short_px"] == minimum
        and report["model"] == model,
        "metadata",
    )
    with (stage / "decisions.csv").open(encoding="utf-8-sig") as f:
        reader = iter(csv.DictReader(f))
        counts = defaultdict(Counter)
        boxes = defaultdict(Counter)
        imgs = defaultdict(Counter)
        paths = defaultdict(list)
        positive = defaultdict(list)
        matrix = Counter()
        seen = set()
        linked = set()
        limit = Decimal(str(minimum)) - Decimal("0.000000001")
        for rec in tqdm(records, desc="Audit links and labels", mininterval=10):
            src = Path(rec["path"])
            split = rec["split"]
            dest = stage / "images" / split / src.name
            txt = stage / "labels" / split / (src.stem + ".txt")
            key = (split, src.stem)
            check(
                key not in linked and not dest.is_symlink() and dest.samefile(src),
                dest,
            )
            check(
                txt.is_file() and not txt.is_symlink() and txt.stat().st_nlink == 1,
                txt,
            )
            linked.add(key)
            if rec["cars"]:
                with Image.open(src) as im:
                    w, h = im.size
            raw = read_original(rec)
            expected = []
            ids = Counter()
            cars = {c["line"]: c for c in rec["cars"]}
            small = retained = 0
            stat = counts[split]
            for n, line in enumerate(
                raw.removeprefix(codecs.BOM_UTF8).splitlines(keepends=True), 1
            ):
                fields = line.split()
                if not fields:
                    expected.append(line)
                    continue
                cid = int(fields[0])
                if cid in (1, 2, 3):
                    stat["input_cars"] += 1
                    car = cars.pop(n)
                    key = car["id"]
                    item = next(reader, None)
                    check(
                        item is not None
                        and (
                            item["split"],
                            item["image"],
                            int(item["source_line"]),
                            int(item["old"]),
                        )
                        == (split, src.name, n, cid),
                        (src, n, "decision row"),
                    )
                    short = min(
                        Decimal(fields[3].decode()) * w, Decimal(fields[4].decode()) * h
                    )
                    check(
                        abs(float(short) - float(item["short_px"])) < 1e-8,
                        (src, n, "size"),
                    )
                    if short < limit:
                        check(
                            key not in predictions
                            and item["status"] == "removed_small"
                            and not any(list(item.values())[6:]),
                            (src, n, "small"),
                        )
                        small += 1
                        continue
                    check(key not in seen, (src, n, "duplicate"))
                    seen.add(key)
                    base, new, scores, original, parts, top, votes, wts, g = (
                        predictions[key]
                    )
                    votes_in = [int(item["vote_" + k]) for k in VOTERS]
                    w_in = [float(item["weight_" + k]) for k in VOTERS]
                    check(
                        votes == votes_in
                        and wts == w_in
                        and item["status"] == "rescored"
                        and int(item["new"]) == new
                        and int(item["five"]) == base
                        and int(item["parts"]) == parts
                        and item["top_part"] == top
                        and float(item["grille_conf"]) == g
                        and ((g > 0) == (votes[-1] == 1)),
                        (src, n, "vote mismatch"),
                    )
                    check(
                        votes.count(new) >= 2
                        and votes[:5].count(base) >= 2
                        and max(wts) <= sum(wts) / 2 + 1e-12,
                        (src, n, "single voter"),
                    )
                    for prefix, vals in [
                        ("five_", original),
                        ("score_", scores),
                        ("delta_", [a - b for a, b in zip(scores, original)]),
                    ]:
                        check(
                            [float(item[prefix + k]) for k in ("head", "tail", "side")]
                            == vals,
                            (src, n, "score"),
                        )
                    recomputed = [
                        sum(w for v, w in zip(votes, wts) if v == j) for j in (1, 2, 3)
                    ]
                    winner = max(
                        (k for k in (1, 2, 3) if votes.count(k) >= 2),
                        key=lambda k: (recomputed[k - 1], votes.count(k)),
                    )
                    check(
                        winner == new
                        and all(abs(a - b) < 1e-12 for a, b in zip(scores, recomputed)),
                        (src, n, "winner"),
                    )
                    stat["parts_voted"] += int(bool(votes[-1]))
                    stat["grille"] += int(g > 0)
                    stat["support_" + str(votes.count(new))] += 1
                    retained += 1
                    stat["changed"] += int(cid != new)
                    stat["parts_changed"] += int(base != new)
                    stat["parts_detected"] += int(parts > 0)
                    matrix[f"{cid}->{new}"] += 1
                    if cid != new:
                        line = re.sub(
                            rb"^(\s*)\d+(?=\s)",
                            lambda m: m[1] + str(new).encode(),
                            line,
                            count=1,
                        )
                    cid = new
                else:
                    stat["other"] += 1
                ids[str(cid)] += 1
                expected.append(line)
            check(not cars, (src, "unvisited cars"))
            payload = b"".join(expected)
            if ids and raw.startswith(codecs.BOM_UTF8):
                payload = codecs.BOM_UTF8 + payload
            if not rec["cars"]:
                check(txt.read_bytes() == raw, txt)
            else:
                check(txt.read_bytes() == (payload if ids else b""), txt)
            stat.update(
                images=1,
                car_images=int(bool(rec["cars"])),
                empty=int(not ids),
                removed=small,
                rescored=retained,
                cars_retained=int(retained > 0),
                with_small=int(small > 0),
            )
            boxes[split].update(ids)
            imgs[split].update(ids.keys())
            path = f"./images/{split}/{src.name}"
            paths[split].append(path)
            if ids:
                positive[split].append(path)
        check(
            next(reader, None) is None and seen == set(predictions), "extra decisions"
        )
    check(
        sum(len(files) for _, _, files in os.walk(stage / "images")) == len(linked)
        and sum(
            name.endswith(".txt")
            for _, _, files in os.walk(stage / "labels")
            for name in files
        )
        == len(linked),
        "file inventory",
    )
    # Derive completeness from the source manifests, independently of the car scan.
    source_data = inspect_source(source)
    for split in SPLITS:
        expected_files = [
            f"./images/{split}/{img.name}" for img in images_for(source_data, split)
        ]
        check(
            paths.get(split, []) == expected_files, f"incomplete source split {split}"
        )
    for suffix, groups in (("", paths), ("_nonempty", positive)):
        path = stage / f"data{suffix}.yaml"
        info = yaml.safe_load(path.read_text(encoding="utf8"))
        expected = dict(path=str(output), names=names, nc=len(names))
        for split, files in groups.items():
            filename = f"{split}{suffix}.txt"
            expected[split] = filename
            check(
                (stage / filename).read_text(encoding="utf8").splitlines() == files,
                filename,
            )
        check(info == expected, path)
    check(report["boxes"] == boxes and report["images"] == imgs, "class counts")
    check(
        report["old_to_new"] == matrix
        and report["splits"].keys() == counts.keys()
        and all(Counter(report["splits"][k]) == stats for k, stats in counts.items()),
        "split counts",
    )
    check(report["totals"] == sum(counts.values(), Counter()), "overall counts")
    return report
