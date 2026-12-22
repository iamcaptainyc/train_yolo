"""Filter small car boxes and relabel every other car with the evaluated six-model scores."""

import argparse
import json
from pathlib import Path
import tempfile

from filelock import FileLock

from inventory import HOME, ROOT, SPLITS, inspect_source, scan
from six_audit import verify
from six_fusion import run_six
from six_output import build
from six_report import write_report

DATA = ROOT / "yolo_datasets"


def main(args):
    source = args.source.resolve(strict=True)
    output = args.output.absolute()
    if (
        output.is_symlink()
        or source == output.resolve()
        or source in output.resolve().parents
    ):
        raise ValueError("Choose a new output directory outside the source")
    output = output.resolve()
    if not args.verify_only and output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if args.verify_only and not output.is_dir():
        raise FileNotFoundError(output)
    dataset = inspect_source(source)
    records = scan(dataset, SPLITS)
    print(
        f"Found {len(records)} car images, {sum(len(r['cars']) for r in records)} car boxes",
        flush=True,
    )
    answers, model = run_six(
        records, args.min_short_px, args.device, args.batch, args.verify_only
    )
    shared = (dataset["names"], args.min_short_px, answers, model)
    if args.verify_only:
        report = verify(records, source, output, output, *shared)
    else:
        output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix="six-", dir=HOME / "cache") as tmp:
            stage = Path(tmp) / "publish"
            stage.mkdir()
            if stage.stat().st_dev != output.parent.stat().st_dev:
                raise ValueError("Staging directory and output must share a filesystem")
            build(records, source, output, stage, *shared)
            report = verify(records, source, output, stage, *shared)
            write_report(stage, report, dataset["names"])
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
    print("VERIFIED", output, json.dumps(report["totals"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=DATA / "coco_animals_vehicles_obstacles"
    )
    parser.add_argument("--output", type=Path, default=DATA / "coco_car_direction_six")
    parser.add_argument("--min-short-px", type=float, default=16.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Read existing predictions and output without running models",
    )
    args = parser.parse_args()
    with FileLock(HOME / "cache/six-export.lock", timeout=0):
        main(args)
