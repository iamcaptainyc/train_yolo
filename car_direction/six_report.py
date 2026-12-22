"""Render the verified counts from the six-vote export."""


def write_report(stage, report, names):
    t = report["totals"]
    splits = report["splits"]
    boxes = report["boxes"]
    images = report["images"]
    lines = [
        "# COCO 轿车方向重标报告",
        "",
        f"全量保留 {t['images']:,} 张原图，含轿车 {t.get('car_images', 0):,} 张，"
        f"无轿车 {t['images'] - t.get('car_images', 0):,} 张。图片为硬链接，标签独立写入，保留原划分和 46 类 ID。",
        f"轿车框共 {t.get('input_cars', 0):,} 个，排除原图短边小于 {report['min_short_px']:g} 像素的 {t.get('removed', 0):,} 个。"
        f"重新投票 {t.get('rescored', 0):,} 个，其中 {t.get('changed', 0):,} 个方向与旧标注不同，"
        f"另有 {t.get('other', 0):,} 个非轿车框原样保留。方向变化数不能代表纠错数。",
        "",
        "| 划分 | 图片 | 原轿车框 | 删除小框 | 重标 | 改方向 | 其他框 | 空标签图片 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, s in [*splits.items(), ("总计", t)]:
        lines.append(
            f"| {k} | "
            + " | ".join(
                str(s.get(a, 0))
                for a in (
                    "images",
                    "input_cars",
                    "removed",
                    "rescored",
                    "changed",
                    "other",
                    "empty",
                )
            )
            + " |"
        )
    lines += [
        "",
        "## 轿车方向变化",
        "",
        "| 旧类别 | 新车头 | 新车尾 | 新车侧 |",
        "|---|---:|---:|---:|",
    ]
    for i in (1, 2, 3):
        lines.append(
            f"| {names[i]} | "
            + " | ".join(
                str(report["old_to_new"].get(f"{i}->{j}", 0)) for j in (1, 2, 3)
            )
            + " |"
        )
    lines += [
        "",
        "## 逐类统计",
        "",
        "同一张图片可以计入多个类别。各划分列展示框数。",
        "",
        "| ID | 类别 | " + " | ".join(splits) + " | 图片合计 | 框合计 |",
        "|---:|---|" + "---:|" * (len(splits) + 2),
    ]
    for i, n in names.items():
        ns = [boxes[k].get(str(i), 0) for k in splits]
        total = sum(images[k].get(str(i), 0) for k in splits)
        lines.append(
            f"| {i} | {n} | " + " | ".join(map(str, ns)) + f" | {total} | {sum(ns)} |"
        )
    lines += [
        "",
        "## 投票和核验",
        "",
        f"检测到中网并投车头票 {t.get('grille', 0)} 次。部件模型共投票 {t.get('parts_voted', 0)} 次，"
        f"与仅用前五个模型相比改变方向 {t.get('parts_changed', 0)} 次。每个结果至少两票支持。",
        "",
        "| 模型 | 车头票重 | 车尾票重 | 车侧票重 |",
        "|---|---:|---:|---:|",
    ]
    for name, info in report["model"]["voting"].items():
        lines.append(
            f"| {name} | " + " | ".join(f"{x:.4f}" for x in info["weights"]) + " |"
        )
    lines += [
        "",
        "票重来自验证集，按模型及其投出的类别分别计算。无证据的一路记 0 票。"
        "decisions.csv 记录原行号、短边、旧类别、前五路判定、六路判定、票重和分数。"
        "分数是权重之和，不表示正确率。removed_small 行没有预测。",
        "",
        "data.yaml 保留全部图片。data_nonempty.yaml 排除空标签图片，复用同一份图片和标注。"
        "两份清单中的多目标图片都已删除过小的轿车框。",
        "",
    ]
    (stage / "REPORT.md").write_text("\n".join(lines), encoding="utf8")
