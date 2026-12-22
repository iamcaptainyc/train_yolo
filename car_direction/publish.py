"""Publish only after an independent reread of image links, labels and both manifests."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import os

from review import preview, reason_rows, validation_rows
from tqdm import tqdm
import yaml

from decision import CLASSES, angle_models, fuse
from inventory import HOME, read_original, rewrite, rows, save, sha


def assert_labels(before, after, updates):
    def records(raw):
        return raw.removeprefix(b"\xef\xbb\xbf").splitlines(keepends=True)

    left, right = records(before), records(after)
    if len(left) != len(right) or before.startswith(b"\xef\xbb\xbf") != after.startswith(b"\xef\xbb\xbf"):
        raise ValueError("Unexpected label file structure change")
    for no, (src, dst) in enumerate(zip(left, right), 1):
        if no not in updates:
            assert_equal = src == dst
        else:
            was, now = updates[no]
            if was not in CLASSES or now not in CLASSES:
                raise ValueError("Non-car edit")
            assert_equal = (
                int(src.split()[0]) == was
                and int(dst.split()[0]) == now
                and src.lstrip()[len(src.split()[0]) :] == dst.lstrip()[len(dst.split()[0]) :]
                and src[: len(src) - len(src.lstrip())] == dst[: len(dst) - len(dst.lstrip())]
            )
        if not assert_equal:
            raise ValueError(f"Unexpected label difference at row {no}")


def publish(records, dataset, output, get, calibrated, cfg, quality):
    names = dataset["names"]
    angled = angle_models(cfg)
    five = cfg.get("mode") == "five"
    pair = cfg.get("mode") == "pair"
    output = output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    stage = HOME / "cache" / ("build-" + sha(str(output).encode())[:16])
    stage.parent.mkdir(exist_ok=True, parents=True)
    if stage.is_symlink():
        raise ValueError("Refuse staging symlink")
    if not stage.exists():
        stage.mkdir()
        (stage / ".building").write_text(str(output), encoding="utf8")
    if not (stage / ".building").is_file() or (stage / ".building").read_text(encoding="utf8") != str(output):
        raise ValueError("Unrecognized staging area")
    if stage.stat().st_dev != output.parent.stat().st_dev:
        raise ValueError("Staging, source and final output must share one filesystem")
    stats, matrix, model_counts = defaultdict(Counter), Counter(), defaultdict(Counter)
    reasons, samples, manifests = Counter(), Counter(), defaultdict(list)
    audit = []
    by_class = Counter()
    image_counts = Counter()
    trusted_boxes, trusted_counts = Counter(), Counter()
    split_boxes = defaultdict(Counter)
    trusted_split_boxes = defaultdict(Counter)
    with (stage / "decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "split",
                "image",
                "line",
                "old",
                "new",
                "trusted",
                "reason",
                *angled,
                "short_px",
                "keypoint_class",
                "keypoint_valid",
                *(["dinov3_class", "dinov3_score", "model_votes"] if five else []),
                "model_evidence",
            ]
        )
        for rec in tqdm(records, desc="Export", mininterval=10):
            split = rec["split"]
            src = Path(rec["path"])
            raw = read_original(rec)
            target = stage / "images" / split / src.name
            label = stage / "labels" / split / (src.stem + ".txt")
            target.parent.mkdir(exist_ok=True, parents=True)
            label.parent.mkdir(exist_ok=True, parents=True)
            if target.is_symlink() or (target.exists() and not target.samefile(src)):
                raise ValueError(f"Unexpected staged file {target}")
            if not target.exists():
                os.link(src, target)
            edits = {}
            trusted = True
            for car in rec["cars"]:
                old = car["old"]
                evidence = get(car["id"])
                final, ok, reason, votes = fuse(old, evidence, calibrated, cfg, car["short_px"])
                edits[car["line"]] = old, final
                trusted &= ok
                matrix[old, final] += 1
                reasons[reason] += 1
                if five:
                    distinct = {v["cls"] for v in votes.values() if v["status"] == "ok"}
                    valid = sum(v["status"] == "ok" for v in votes.values())
                    if valid < 2:
                        status = "not_comparable"
                    else:
                        status = "different" if len(distinct) > 1 else "same"
                    stats[split][status] += 1
                    raw_angles = (votes["cfv"]["raw_cls"], votes["kitti"]["cls"], votes["orient"]["cls"])
                    stats[split]["three_angles_same"] += int(len(set(raw_angles)) == 1)
                for model, v in votes.items():
                    model_counts[model][v["cls"] if not five or v["status"] == "ok" else 0] += 1
                if len({v["cls"] for v in votes.values()}) == 1 and (
                    not five or all(v["status"] == "ok" for v in votes.values())
                ):
                    stats[split]["agreement"] += 1
                stats[split]["cars"] += 1
                stats[split]["accepted"] += int(ok)
                stats[split]["changed"] += int(old != final)
                kp = evidence.get("keypoints", {"cls": "", "valid": False})
                if pair:
                    model_counts["cfv_reference"][evidence["cfv_reference"]["cls"]] += 1
                writer.writerow(
                    [
                        split,
                        src.name,
                        car["line"],
                        old,
                        final,
                        int(ok),
                        reason,
                        *(votes[m]["angle"] for m in angled),
                        car["short_px"] if five else round(car["short_px"], 3),
                        kp["cls"],
                        "" if pair else int(kp["valid"]),
                        *(
                            [
                                votes["dinov3"]["cls"],
                                votes["dinov3"]["score"],
                                json.dumps(votes, separators=(",", ":"), allow_nan=False),
                            ]
                            if five
                            else []
                        ),
                        json.dumps(evidence, separators=(",", ":"), allow_nan=False),
                    ]
                )
                group = f"{old}_to_{final}" if old != final else reason
                if samples[group] < cfg["preview_count"]:
                    preview(
                        src,
                        car,
                        final,
                        reason,
                        stage / "preview" / group / f"{src.stem}_{car['line']}.jpg",
                    )
                    samples[group] += 1
            new = rewrite(raw, edits)
            part = label.with_suffix(".part")
            part.write_bytes(new)
            part.replace(label)
            line = "./" + target.relative_to(stage).as_posix() + "\n"
            manifests[split].append(line)
            if trusted:
                manifests[split + "_trusted"].append(line)
            stats[split]["images"] += 1
            stats[split]["trusted_images"] += int(trusted)
            counts = Counter(cid for _, cid, _ in rows(new))
            split_boxes[split].update(counts)
            if trusted:
                trusted_boxes.update(counts)
                trusted_counts.update(counts.keys())
                trusted_split_boxes[split].update(counts)
            by_class.update(counts)
            image_counts.update(counts.keys())
            stats[split]["other"] += sum(v for cid, v in counts.items() if cid not in CLASSES)
            audit.append((rec, target, label, edits))
    splits = list(stats)
    for split in splits:
        if not manifests[split + "_trusted"]:
            raise ValueError(f"No fully trusted images in {split}, inspect calibration")
    if not splits:
        raise ValueError("No eligible car images")
    for suffix in ("", "_trusted"):
        data = dict(path=str(output), nc=len(names), names=names)
        for split in splits:
            file = stage / (split + suffix + ".txt")
            data[split] = file.name
            links = manifests[split + suffix]
            file.write_text("".join(links), encoding="utf8")
            if file.read_text(encoding="utf8").splitlines(True) != links or len(links) != len(set(links)):
                raise ValueError(f"Manifest mismatch: {file}")
        (stage / ("data" + suffix + ".yaml")).write_text(
            yaml.safe_dump(data, sort_keys=False), encoding="utf8"
        )
    for rec, target, label, edits in tqdm(audit, desc="Audit", mininterval=10):
        if not target.samefile(rec["path"]) or label.stat().st_nlink != 1:
            raise ValueError(f"Image/link audit failed {target}")
        assert_labels(read_original(rec), label.read_bytes(), edits)
    for folder in ("images", "labels"):
        if sum(p.is_file() for p in (stage / folder).rglob("*")) != len(audit):
            raise ValueError(f"Stale staged {folder}")
    totals = sum(stats.values(), Counter())
    lines = [
        "# COCO 轿车朝向复核",
        "",
        f"共 {totals['images']:,} 张含轿车的图片，{totals['cars']:,} 个轿车框。"
        f"修改 {totals['changed']:,} 个，{totals['cars'] - totals['accepted']:,} 个保留原方向待定。",
        "",
        f"逐行复核通过，保留其他类别 {totals['other']:,} 个框。所有图片均为硬链接。",
        "",
        "完整集用 data.yaml，高可信集用 data_trusted.yaml。两个清单共用图片与标签。",
        "",
        (
            "双模型复核。CFV 特征匹配与 Orient Anything V2 分别判断，CFV 原始角度只作对照。"
            if pair
            else "五模型逐框复核。CFV 特征匹配、KITTI、Orient Anything V2、DINOv3 与 Apollo-24 各计一票。至少三票同向且有稳定角度支持才采纳。车头车尾直接冲突或关键点反对时保留原标注。"
            if five
            else "三个角度模型交叉复核，关键点仅在参考集验证达标后参与。"
        ),
        "",
        "| 划分 | 完整图片 | 全图可信 | 轿车框 | 改动 | 未确定 | "
        + ("五票一致" if five else "原始角度同类")
        + " |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split in splits + ["合计"]:
        st = totals if split == "合计" else stats[split]
        lines.append(
            f"| {split} | {st['images']} | {st['trusted_images']} | {st['cars']} | {st['changed']} | "
            f"{st['cars'] - st['accepted']} | {st['agreement'] / st['cars']:.1%} |"
        )
    lines += [
        "",
        "## 方向改动（含保留的原标签）",
        "",
        "| 原方向 | 车头 | 车尾 | 车侧 |",
        "|---|---:|---:|---:|",
    ]
    lines += [f"| {name} | {matrix[i, 1]} | {matrix[i, 2]} | {matrix[i, 3]} |" for i, name in CLASSES.items()]
    if five:
        total = totals["cars"]
        comparable = totals["same"] + totals["different"]
        lines += [
            "",
            "## 覆盖与分歧",
            "",
            f"采纳 {totals['accepted']:,} 个框（{totals['accepted'] / total:.2%}），其中 {totals['accepted'] - totals['changed']:,} 个与原类别一致。"
            f"整图通过 {totals['trusted_images']:,} 张（{totals['trusted_images'] / totals['images']:.2%}）。",
            "",
            f"CFV 原始回归、KITTI 和 Orient 的对齐角度在门槛筛选前有 {totals['three_angles_same']:,} 个同类"
            f"（{totals['three_angles_same'] / total:.2%}），其余 {total - totals['three_angles_same']:,} 个有分歧。"
            "正式投票只使用 CFV 的参考匹配结果。",
            "",
            f"五模型中有 {comparable:,} 个框获得至少两张有效票，其中 {totals['same']:,} 个所有有效票同向，"
            f"{totals['different']:,} 个有分歧。另有 {totals['not_comparable']:,} 个框不足两票。"
            "有效票同向还需满足最少三票、角度和框大小条件。",
        ]
    lines.extend(reason_rows(reasons, cfg))
    lines += ["", "## 模型预测分布", "", "| 模型 | 车头 | 车尾 | 车侧 |", "|---|---:|---:|---:|"]
    lines += [f"| {m} | {row[1]} | {row[2]} | {row[3]} |" for m, row in model_counts.items()]
    lines += [
        "",
        "## 参考集验证",
        "",
        f"参考数据 `{cfg.get('reference', '—')}`，对照划分 `{cfg.get('validation_split', '—')}`。",
        "",
        "| 模型 | 采纳框 | 总框 | 采纳准确率 | 车头车尾互判 |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, row in quality.items():
        acc = f"{row['correct'] / row['accepted']:.2%}" if row["accepted"] else "—"
        lines.append(f"| {m} | {row['accepted']} | {row['total']} | {acc} | {row['flipped']} |")
    if five:
        lines += [
            "",
            "模型预测分布仅统计达到投票门槛的框。每个模型都处理了全部轿车框，原始输出和弃权原因见 decisions.csv。",
            "",
            "### 各模型参与情况",
            "",
            "| 模型 | 参与投票 | 弃权 |",
            "|---|---:|---:|",
        ]
        for m, counts in model_counts.items():
            lines.append(f"| {m} | {sum(counts.values()) - counts[0]} | {counts[0]} |")
    lines.extend(validation_rows(quality))
    lines += [
        "",
        "参考集结果只衡量该来源。COCO 一致率不能代表真实准确率。",
        "",
        "## 类别统计",
        "",
        "| ID | 类别 | 完整图片 | 完整框 | 可信图片 | 可信框 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {i} | {name} | {image_counts[i]} | {by_class[i]} | {trusted_counts[i]} | {trusted_boxes[i]} |"
        for i, name in names.items()
    ]
    if five:
        lines += [
            "",
            "## 可信图片中的轿车方向",
            "",
            "| 划分 | 车头框 | 车尾框 | 车侧框 |",
            "|---|---:|---:|---:|",
        ]
        for split in splits:
            row = trusted_split_boxes[split]
            lines.append(f"| {split} | {row[1]} | {row[2]} | {row[3]} |")
        for split in splits:
            if not all(trusted_split_boxes[split][i] for i in CLASSES):
                lines.extend(["", f"提示，{split} 的可信清单有方向类别缺失，不适合单独评估三类。"])
    lines += ["", "逐框证据见 decisions.csv，示例见 preview/。"]
    (stage / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    save(
        stage / "report.json",
        dict(
            splits=stats,
            reasons=reasons,
            models=model_counts,
            classes=by_class,
            image_counts=image_counts,
            calibration=calibrated,
            validation=quality,
            settings=cfg,
            split_boxes=split_boxes,
            trusted_boxes=trusted_boxes,
            trusted_image_counts=trusted_counts,
            trusted_split_boxes=trusted_split_boxes,
            transitions={f"{i}->{j}": n for (i, j), n in matrix.items()},
        ),
    )
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    stage.rename(output)
    (output / ".building").unlink()
    print(output, dict(totals), flush=True)
