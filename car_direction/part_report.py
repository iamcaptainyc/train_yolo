"""Generate the human-readable paired test report."""

import csv
from pathlib import Path

LABELS = ("车头", "车尾", "车侧")
METHODS = {"legacy": "原五模型流程", "angular": "全框方向融合对照"}
GROUPS = {
    "short_lt16": "小于 16 像素",
    "short_16_31": "16–31 像素",
    "short_32_63": "32–63 像素",
    "short_ge64": "至少 64 像素",
    "grille": "检出中网",
    "no_parts": "未检出部件",
}


def table(title, rows):
    lines = [
        f"### {title}",
        "",
        "| 分组 | 框数 | 加入前 | 加入后 | 变化（百分点） | 纠正 | 改错 | 错改成另一错类 | 净增正确 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in rows:
        if not r:
            continue
        n = r["n"]
        lines.append(
            f"| {name} | {n} | {r['before']}/{n} ({r['before'] / n:.2%}) | "
            f"{r['after']}/{n} ({r['after'] / n:.2%}) | {100 * r['net'] / n:+.2f} | "
            f"{r['fixed']} | {r['regressed']} | {r['changed_wrong']} | {r['net']:+} |"
        )
    return lines + [""]


def switches(path, method):
    from collections import Counter

    counts = Counter()
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            a, b = int(row[method + "_before"]), int(row[method + "_all_parts"])
            if a != b:
                counts[a, b, row[method + "_change"]] += 1
    out = ["| 方向变化 | 纠正 | 改错 | 仍错 |", "|---|---:|---:|---:|"]
    for a, b in ((1, 2), (2, 1), (1, 3), (3, 1), (2, 3), (3, 2)):
        out.append(
            f"| {LABELS[a - 1]} → {LABELS[b - 1]} | {counts[a, b, 'fixed']} | "
            f"{counts[a, b, 'regressed']} | {counts[a, b, 'changed_wrong']} |"
        )
    return out + [""]


def report_md(report, output):
    lines = [
        "# 车辆部件辅助判断方向的对照实验",
        "",
        f"按人工标注车框统计方向分类准确率。每一行的分母是该真实类别的框数，包含未检出部件的框。"
        f"在验证集的 {report['val_images']} 张图、{report['val_boxes']} 个车框上确定参数，测试集只评分。",
        "",
        "原五模型流程复用原评测脚本。先以 CFV 的单次判定模拟初始结果，再应用五模型复核。"
        "全框方向融合使用四个方向模型的输出和关键点，在验证集上拟合方向得分，每个框都给出预测。"
        "两种基线分别冻结，比较只在同一基线内进行。",
        "",
        "RealCars 对原框裁剪图做 800 像素分割。用各部件的最高和次高置信度、掩码面积与水平位置，"
        "在验证集上拟合对三类得分的修正量。五折按图片分组，按验证误差选择岭回归强度。"
        "缺少对应部件时修正量为零。原图、原标注保持不变。",
        "",
    ]
    for key, s in report["sets"].items():
        g = s["grille_truth"]
        dataset = Path(
            report["reference"] if key == "test" else report["external"]
        ).name
        lines += [
            f"## {dataset}/test",
            "",
            f"共 {s['images']} 张图、{s['boxes']} 个车框，{s['detected']} 个至少检出一个部件，"
            f"{s['grille']} 个检出中网。检出中网的车框中，真实车头 {g[0]} 个、车尾 {g[1]} 个、车侧 {g[2]} 个。",
            "",
        ]
        for method, title in METHODS.items():
            v = s[method]
            block = v["all_parts"]
            rows = list(zip(LABELS, block["classes"])) + [("全部", block["total"])]
            lines += table(title + "加入全部部件", rows)
            lo, hi = block["total"]["ci95_pp"]
            lines += [
                f"按图配对重采样 5,000 次，整体准确率变化的 95% 区间为 {lo:+.2f} 到 {hi:+.2f} 个百分点。",
                "",
            ]
            lines += table(
                title + "的部件对照",
                [
                    (lab, v[arm]["total"])
                    for lab, arm in (
                        ("只加中网", "grille"),
                        ("加入其他 20 类部件", "without_grille"),
                        ("加入全部 21 类部件", "all_parts"),
                        ("20 类与 21 类比较", "add_grille_last"),
                    )
                ],
            )
            lines += switches(output / f"{key}.csv", method)
            lines += table(
                title + "按车框短边和来源统计",
                [(GROUPS.get(k, k), r) for k, r in v["groups"].items()],
            )
    lines += [
        "## 核对明细",
        "",
        "CSV 的 truth 为真实方向，1、2、3 依次为车头、车尾、车侧。legacy 是原流程，angular 是全框方向融合。"
        "before 和 all_parts 分别为加入前和加入全部部件后，grille 为只加中网，without_grille 为加入其余部件。"
        "fixed 为纠正，regressed 为改错，changed_wrong 为错改成另一错类。"
        "直接用 image 和 line 可查原图及标签行。混淆矩阵在 summary.json，真实类别按行，预测类别按列。",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf8")
