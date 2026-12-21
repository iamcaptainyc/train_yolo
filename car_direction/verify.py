"""Audit the finished dataset against its untouched source. Runs offline, without model imports."""

from collections import Counter
import argparse
import csv
import json
from pathlib import Path
import re
import yaml

from inventory import HOME, ROOT, SPLITS, images_for, inspect_source, label_for, save
from decision import CLASSES


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def manifest(folder, name, expected):
    lines = (folder / name).read_text(encoding="utf8").splitlines()
    check(len(lines) == len(expected) and set(lines) == expected, f"Manifest mismatch: {name}")


def verify(source, output):
    data = inspect_source(source)
    full, trusted = [
        yaml.safe_load((output / file).read_text(encoding="utf8"))
        for file in ("data.yaml", "data_trusted.yaml")
    ]
    for info in (full, trusted):
        check(info["names"] == data["names"] and info["nc"] == 46, "Class table mismatch")
        check(Path(info["path"]).resolve() == output.resolve(), "Wrong output path")
    report = json.loads((output / "report.json").read_text(encoding="utf8"))
    decisions = {}
    with (output / "decisions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["split"], row["image"], int(row["line"])
            check(key not in decisions, f"Duplicate decision {key}")
            decisions[key] = int(row["old"]), int(row["new"]), int(row["trusted"])
    classes, images, changes = Counter(), Counter(), Counter()
    counters = {}
    expected_images, expected_labels = set(), set()
    safe_images, safe_counts = Counter(), Counter()
    for split in SPLITS:
        totals, all_files, safe_files = Counter(), set(), set()
        all_boxes, safe_boxes = Counter(), Counter()
        for image in images_for(data, split):
            label = label_for(image)
            if not label.is_file():
                continue
            src = label.read_bytes().splitlines(keepends=True)
            cars = {}
            for no, line in enumerate(src, 1):
                pieces = line.removeprefix(b"\xef\xbb\xbf").split()
                if pieces and int(pieces[0]) in CLASSES:
                    cars[no] = int(pieces[0])
            if not cars:
                continue
            link = output / "images" / split / image.name
            dest = output / "labels" / split / (image.stem + ".txt")
            check(not link.is_symlink() and link.samefile(image), f"Wrong image {link}")
            check(not dest.is_symlink() and dest.stat().st_nlink == 1, f"Linked label {dest}")
            check(link not in expected_images and dest not in expected_labels, f"Collision {link}")
            expected_images.add(link)
            expected_labels.add(dest)
            target = dest.read_bytes().splitlines(keepends=True)
            check(len(target) == len(src), f"Line count changed {label}")
            good = True
            per_file = Counter()
            for no, (left, right) in enumerate(zip(src, target), 1):
                key = (split, image.name, no)
                if no in cars:
                    old, new, ok = decisions.pop(key)
                    check(ok in (0, 1) and old == cars[no] and new in CLASSES, f"Bad decision {key}")
                    check(ok or old == new, f"Untrusted edit {key}")
                    if old != new:
                        left, count = re.subn(
                            rb"^((?:\xef\xbb\xbf)?[ \t]*)\d+(?=\s)",
                            lambda m: m[1] + str(new).encode(),
                            left,
                            count=1,
                        )
                        check(count == 1, f"Invalid label {key}")
                    changes[f"{old}->{new}"] += 1
                    totals.update(cars=1, accepted=ok, changed=int(old != new))
                    good &= bool(ok)
                check(left == right, f"Unexpected byte change {label}:{no}")
                fields = right.removeprefix(b"\xef\xbb\xbf").split()
                if fields:
                    c = int(fields[0])
                    classes[str(c)] += 1
                    per_file[str(c)] += 1
                    if no not in cars:
                        totals["other"] += 1
            images.update(per_file.keys())
            all_boxes.update(per_file)
            totals.update(images=1, trusted_images=int(good))
            line = "./" + link.relative_to(output).as_posix()
            all_files.add(line)
            if good:
                safe_files.add(line)
                safe_images.update(per_file.keys())
                safe_counts.update(per_file)
                safe_boxes.update(per_file)
        if all_files:
            manifest(output, full[split], all_files)
            manifest(output, trusted[split], safe_files)
            check(
                all(report["splits"][split].get(k, 0) == v for k, v in totals.items()),
                f"Counts {split}",
            )
            check(all_boxes == report["split_boxes"][split], f"Split counts {split}")
            check(safe_boxes == report["trusted_split_boxes"][split], f"Trusted counts {split}")
            counters[split] = totals
        else:
            check(split not in full and split not in trusted, f"Unexpected split {split}")
    check(counters and not decisions, "Missing or extra decisions")
    for subdir, expected in [("images", expected_images), ("labels", expected_labels)]:
        found = {f for f in (output / subdir).rglob("*") if f.is_file()}
        check(found == expected, f"Unexpected files under {subdir}")
    check(classes == report["classes"] and images == report["image_counts"], "Wrong class totals")
    check(
        safe_counts == report["trusted_boxes"] and safe_images == report["trusted_image_counts"],
        "Wrong trusted class totals",
    )
    check(changes == report["transitions"], "Wrong transition counts")
    return dict(
        source=str(source),
        output=str(output),
        splits=counters,
        totals=sum(counters.values(), Counter()),
        transitions=changes,
        result="PASS",
    )


if __name__ == "__main__":
    root = ROOT / "yolo_datasets"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "coco_animals_vehicles_obstacles")
    parser.add_argument("--output", type=Path, default=root / "coco_car_direction")
    args = parser.parse_args()
    result = verify(args.source, args.output)
    save(HOME / "reports/independent_audit.json", result)
    print(result, flush=True)
