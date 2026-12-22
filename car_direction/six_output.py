"""Build a fresh YOLO dataset. Images are linked, label files are never linked."""

import codecs
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path

from tqdm import tqdm
import yaml

from inventory import CLASSES, read_original, rewrite, rows, save
from six_fusion import eligible
from vote_six import VOTERS

COLUMNS = (
    "split",
    "image",
    "source_line",
    "old",
    "short_px",
    "status",
    "five",
    "new",
    "five_head",
    "five_tail",
    "five_side",
    "delta_head",
    "delta_tail",
    "delta_side",
    "score_head",
    "score_tail",
    "score_side",
    "parts",
    "top_part",
    "grille_conf",
    *(f"vote_{m}" for m in VOTERS),
    *(f"weight_{m}" for m in VOTERS),
)


def edit(raw, changed, removed):
    if removed.intersection(changed):
        raise ValueError("A car cannot be removed and reclassified")
    source = {i: c for i, c, _ in rows(raw) if c in CLASSES}
    if set(source) != set(changed) | set(removed):
        raise ValueError("Missing or unexpected car decision")
    updated = rewrite(raw, changed)
    body = updated.removeprefix(codecs.BOM_UTF8)
    output = b"".join(
        line
        for i, line in enumerate(body.splitlines(keepends=True), 1)
        if i not in removed
    )
    if not output.strip():
        return b""
    return (codecs.BOM_UTF8 if updated.startswith(codecs.BOM_UTF8) else b"") + output


def decision(rec, car, minimum, predictions):
    prefix = (
        rec["split"],
        Path(rec["path"]).name,
        car["line"],
        car["old"],
        car["short_px"],
    )
    if not eligible(car["short_px"], minimum):
        if car["id"] in predictions:
            raise ValueError("Excluded car reached inference")
        return (*prefix, "removed_small", *([""] * (len(COLUMNS) - len(prefix) - 1)))
    five, new, scores, original, n, part, votes, weight, grille = predictions[car["id"]]
    if (
        new not in CLASSES
        or five not in CLASSES
        or len(scores) != 3
        or votes.count(new) < 2
    ):
        raise ValueError("Invalid car prediction")
    return (
        *prefix,
        "rescored",
        five,
        new,
        *original,
        *(a - b for a, b in zip(scores, original)),
        *scores,
        n,
        part,
        grille,
        *votes,
        *weight,
    )


def manifests(stage, output, names, files, suffix):
    info = {"path": str(output)}
    for split, lines in files.items():
        if not lines:
            continue
        file = f"{split}{suffix}.txt"
        (stage / file).write_text(
            "".join(f"{line}\n" for line in lines), encoding="utf8"
        )
        info[split] = file
    info.update(nc=len(names), names=names)
    (stage / f"data{suffix}.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True, sort_keys=False), encoding="utf8"
    )


def build(records, source, output, stage, names, minimum, predictions, model):
    splits = defaultdict(Counter)
    boxes = defaultdict(Counter)
    images = defaultdict(Counter)
    files, nonempty = defaultdict(list), defaultdict(list)
    matrix = Counter()
    for split in {r["split"] for r in records}:
        for kind in ("images", "labels"):
            (stage / kind / split).mkdir(parents=True)
    with (stage / "decisions.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for rec in tqdm(records, desc="Link images and write YOLO", mininterval=10):
            split = rec["split"]
            counts = splits[split]
            src = Path(rec["path"])
            raw = read_original(rec)
            new_image = stage / "images" / split / src.name
            label = stage / "labels" / split / (src.stem + ".txt")
            if src.is_symlink():
                raise ValueError(f"Need a regular image for hardlinks: {src}")
            os.link(src, new_image)
            changes = {}
            removed = set()
            for c in rec["cars"]:
                writer.writerow(decision(rec, c, minimum, predictions))
                counts["input_cars"] += 1
                if not eligible(c["short_px"], minimum):
                    removed.add(c["line"])
                    counts["removed"] += 1
                    continue
                before, after, _, _, n, _, votes, _, grille = predictions[c["id"]]
                changes[c["line"]] = (c["old"], after)
                counts["rescored"] += 1
                counts["changed"] += int(c["old"] != after)
                counts["parts_changed"] += int(before != after)
                counts["parts_voted"] += int(bool(votes[-1]))
                counts["grille"] += int(grille > 0)
                counts["support_" + str(votes.count(after))] += 1
                counts["parts_detected"] += int(n > 0)
                matrix[f"{c['old']}->{after}"] += 1
            result = edit(raw, changes, removed) if rec["cars"] else raw
            with label.open("xb") as stream:
                stream.write(result)
            ids = Counter(c for _, c, _ in rows(result))
            counts["other"] += sum(n for c, n in ids.items() if c not in CLASSES)
            counts["images"] += 1
            counts["car_images"] += int(bool(rec["cars"]))
            counts["empty"] += int(not ids)
            counts["with_small"] += int(bool(removed))
            counts["cars_retained"] += int(bool(changes))
            boxes[split].update(ids)
            images[split].update(ids.keys())
            item = "./" + new_image.relative_to(stage).as_posix()
            files[split].append(item)
            if ids:
                nonempty[split].append(item)
    totals = sum(splits.values(), Counter())
    if totals["rescored"] != len(predictions) or totals["input_cars"] != totals[
        "removed"
    ] + len(predictions):
        raise ValueError("Unexpected number of predictions")
    manifests(stage, output, names, files, "")
    manifests(stage, output, names, nonempty, "_nonempty")
    report = dict(
        source=str(source),
        output=str(output),
        min_short_px=minimum,
        model=model,
        splits=splits,
        totals=totals,
        old_to_new=matrix,
        boxes=boxes,
        images=images,
    )
    save(stage / "report.json", report)
    return report
