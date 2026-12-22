"""Add a validation appendix for an audited direction export. No model downloads or inference."""

from collections import Counter
import argparse
import json
from pathlib import Path
import csv

from audit_changes import compare
from inventory import HOME, ROOT, load_dataset, scan
from decision import CLASSES


def ratio(n, d):
    return f"{n / d:.2%}" if d else "—"


def pair_comparison(output, pair, audit, cal, checks, ref, sample):
    """Use the exact same input boxes for both reviews. Avoid treating old labels as ground truth."""
    from verify import verify

    base = json.loads((HOME / "reports/calibration_pair.json").read_text())
    previous = json.loads((pair / "report.json").read_text())
    if previous["settings"]["mode"] != "pair" or previous["calibration"] != base["fit"]:
        raise ValueError("Pair report and calibration do not correspond")
    if (
        any(cal["models"][k] != v for k, v in base["models"].items())
        or base["models"] != previous["settings"]["signatures"]
    ):
        raise ValueError("CFV or Orient versions differ")
    prior = verify(Path(audit["source"]), pair)

    def choices(folder):
        with (folder / "decisions.csv").open(encoding="utf-8-sig", newline="") as stream:
            return {
                (r["split"], r["image"], r["line"]): int(r["new"])
                for r in csv.DictReader(stream)
                if r["trusted"] == "1"
            }

    old, new = choices(pair), choices(output)
    both = old.keys() & new.keys()
    diff = sum(old[k] != new[k] for k in both)
    a, b = prior["totals"], audit["totals"]
    lines = [
        "",
        "## 双模型与五模型对照",
        "",
        "两版从同一份原始标注独立复核。COCO 没有人工方向真值，改动数不等于纠正数。",
        "",
        "| COCO | 采纳框 | 改动框 | 待定框 | 整图通过 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, t in (("双模型", a), ("五模型", b)):
        lines.append(
            f"| {name} | {t['accepted']:,} | {t['changed']:,} | {t['cars'] - t['accepted']:,} | {t['trusted_images']:,} |"
        )
    lines += [
        "",
        f"两版共同采纳 {len(both):,} 个框，其中 {diff:,} 个方向不同。仅双模型采纳 {len(old) - len(both):,} 个，仅五模型采纳 {len(new) - len(both):,} 个。",
        "",
        "| 有方向标注的对照集 | 方式 | 采纳正确/采纳 | 采纳精度 | 覆盖率 | 全部正确/总框 | 全部准确率 | 纠正 | 由对改错 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, (title, reviewed) in enumerate(checks):
        pair_result = compare(ref if idx == 0 else sample, base, idx != 0)
        if pair_result["before"] != reviewed["before"]:
            raise ValueError(f"Reference data or original predictions differ for {title}")
        for name, result in (("双模型", pair_result), ("五模型", reviewed)):
            actions = result["counts"]
            correct = result["after"]["correct"]
            total = result["after"]["total"]
            ok = result["accepted"]["correct"]
            n = result["accepted"]["accepted"]
            lines.append(
                f"| {title} | {name} | {ok}/{n} | {ratio(ok, n)} | {ratio(n, total)} | {correct}/{total} | {ratio(correct, total)} | {actions['fixed']} | {actions['regressed']} |"
            )
    lines += ["", "采纳精度只统计通过复核的框。全部准确率还包含未采纳的框，这些框保留旧版 CFV 的判断。"]
    return lines


def generate(output, external=None, pair=None):
    folder = HOME / "reports"
    info = json.loads((output / "report.json").read_text())
    mode = info["settings"]["mode"]
    if mode not in ("pair", "five"):
        raise ValueError("Expected pair or five model output")
    audit = json.loads(
        (folder / ("independent_audit_five.json" if mode == "five" else "independent_audit.json")).read_text()
    )
    if audit["result"] != "PASS" or Path(audit["output"]).resolve() != output.resolve():
        raise ValueError("Run verify.py on this output first")
    cal = json.loads((folder / f"calibration_{mode}.json").read_text())
    if info["settings"]["signatures"] != cal["models"] or info["calibration"] != cal["fit"]:
        raise ValueError("Model or calibration mismatch")
    ref = json.loads((HOME / "cache/reference.json").read_text())[1]
    checks = [("参考测试集", compare(ref, cal, False))]
    if external:
        sample = scan(load_dataset(external), ["test"], reference=True)
        checks.append((external.name, compare(sample, cal, True)))
    totals = audit["totals"]
    lines = [
        "# 轿车方向复核效果",
        "",
        "本批使用 CFV 特征匹配、KITTI、Orient Anything V2、DINOv3 和 Apollo-24。原始 CFV 回归角仅作对照。"
        if mode == "five"
        else "本批使用 CFV 特征匹配和 Orient Anything V2。原始 CFV 回归角仅作对照。",
        "",
        f"COCO 共 {totals['cars']:,} 个轿车框，采纳 {totals['accepted']:,} 个，"
        f"其中改动方向 {totals['changed']:,} 个。其余 {totals['cars'] - totals['accepted']:,} 个沿用原始方向，尚未确认。"
        "COCO 的方向来自伪标签，无法直接计算真实纠错率。",
        "",
        "## 对照集复测",
        "",
        "在有方向标注的另一批图片上，先重建旧版 CFV 判定，再应用本次复核。未采纳的框沿用旧判定。",
        "",
        "| 数据 | 框 | 原方法正确 | 复核后正确 | 原准确率 | 复核后准确率 | 纠正 | 由对改错 | 改后仍错 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for title, x in checks:
        counts = x["counts"]
        old, new, total = x["before"]["correct"], x["after"]["correct"], x["before"]["total"]
        lines.append(
            f"| {title} | {total} | {old} | {new} | {ratio(old, total)} | {ratio(new, total)} | "
            f"{counts['fixed']} | {counts['regressed']} | {counts['changed_but_incorrect']} |"
        )
    lines += [
        "",
        "### 仅看自动采纳的框",
        "",
        "| 数据 | 采纳数 | 采纳正确 | 采纳准确率 | 覆盖率 | 车头正确/采纳 | 车尾正确/采纳 | 车侧正确/采纳 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for title, x in checks:
        result = x["accepted"]
        n, correct = result["accepted"], result["correct"]
        per = [result["classes"][str(i)] for i in CLASSES]
        by_class = " | ".join(f"{d['correct']}/{d['predicted']}" for d in per)
        lines.append(
            f"| {title} | {n} | {correct} | {ratio(correct, n)} | {ratio(n, result['total'])} | {by_class} |"
        )
    if external and (external / "manifest.csv").is_file():
        with (external / "manifest.csv").open(encoding="utf-8-sig") as f:
            groups = {
                r.get("image"): r.get("source_dataset", "")
                for r in csv.DictReader(f)
                if r.get("split") == "test"
            }
        by_origin = Counter()
        for rec in sample:
            by_origin[groups.get(Path(rec["path"]).name, "未注明")] += len(rec["cars"])
        lines += ["", f"{external.name} 原测试划分含轿车框（按来源）", ""]
        lines.extend(f"- {group} 共 {n} 个" for group, n in by_origin.most_common())
    lines += [
        "",
        "各对照集的拍摄环境、合成图占比和类别比例可能不同。小样本类别的精确率波动较大。",
        "",
        "## 按框大小核对 COCO 处理结果",
        "",
        "| 原框短边（像素） | 总数 | 自动采纳 | 其中改动 | 保留待定 |",
        "|---|---:|---:|---:|---:|",
    ]
    sizes = Counter()
    edits = Counter()
    ok = Counter()
    bounds = [0, 16, 32, 64, 128]
    cars = json.loads((HOME / "cache/cars.json").read_text())
    dimensions = {
        (rec["split"], Path(rec["path"]).name, c["line"]): c["short_px"] for rec in cars for c in rec["cars"]
    }
    with (output / "decisions.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            short = dimensions[row["split"], row["image"], int(row["line"])]
            key = max(i for i, v in enumerate(bounds) if v <= short)
            sizes[key] += 1
            ok[key] += int(row["trusted"])
            edits[key] += int(row["old"] != row["new"])
    if (sum(sizes.values()), sum(ok.values()), sum(edits.values())) != (
        totals["cars"],
        totals["accepted"],
        totals["changed"],
    ):
        raise ValueError("Totals differ from audit")
    for key, label in enumerate(["<16", "16 至 <32", "32 至 <64", "64 至 <128", "≥128"]):
        lines.append(f"| {label} | {sizes[key]} | {ok[key]} | {edits[key]} | {sizes[key] - ok[key]} |")
    lines += ["", "完整集和可信集共用图片。训练时选其中一个，避免和原数据中的同一批轿车图片重复计入。"]
    if pair is not None:
        if mode != "five":
            raise ValueError("--compare-pair requires five-model output")
        lines.extend(pair_comparison(output, pair, audit, cal, checks, ref, sample if external else None))
    dest = output / "VALIDATION.md"
    content = "\n".join(lines) + "\n"
    if dest.exists():
        if dest.read_text(encoding="utf8") != content:
            raise FileExistsError(dest)
    else:
        with dest.open("x", encoding="utf8") as f:
            f.write(content)
    print(dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "yolo_datasets/coco_car_direction_pair")
    p.add_argument("--external", type=Path)
    p.add_argument("--compare-pair", type=Path)
    args = p.parse_args()
    generate(args.output, args.external, args.compare_pair)
