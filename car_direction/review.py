"""Human-readable checks for a car-direction review."""

from math import ceil, floor

from PIL import Image, ImageDraw, ImageFont

from decision import CLASSES


REASONS = {
    "consensus_3": "三票同向，含稳定角度",
    "consensus_4": "四票同向，含稳定角度",
    "consensus_5": "五票一致",
    "opposite_end_conflict": "车头与车尾直接冲突",
    "no_stable_angle": "缺少稳定角度支持",
    "pair_consensus": "相似车辆方向与 Orient Anything 一致",
    "pair_conflict": "相似车辆方向与 Orient Anything 冲突",
    "unsteady_orient": "Orient Anything 朝向不稳定或靠近分界",
    "insufficient_neighbors": "参考车辆间方向不一致",
    "out_of_reference": "与参考车辆的相似度偏低",
    "unanimous": "三个角度模型一致",
    "two_plus_keypoints": "两个角度模型与关键点一致",
    "low_resolution": "短边像素不足",
    "split_or_uncertain": "稳定投票不足或方向分散",
    "angle_disagreement": "投票同类但角度差距大",
    "keypoint_conflict": "关键点与投票冲突",
    "no_keypoint_support": "两票同向但缺少关键点佐证",
    "weak_agreement": "按参考集准确率加权后支持不足",
}


def reason_rows(reasons, cfg):
    lines = [
        "",
        "## 采纳与保留依据",
        "",
        f"原图中框短边低于 {cfg.get('min_short_px', 0)} 像素的轿车框保留旧方向，不纳入可信集。"
        "只要一张图片中有一个方向待定，该图就只进入完整集。",
        "",
        "| 处理原因 | 轿车框 |",
        "|---|---:|",
    ]
    for code, amount in reasons.most_common():
        lines.append(f"| {REASONS.get(code, code)} | {amount} |")
    return lines


def validation_rows(quality):
    row = quality.get("accepted_only")
    if not row:
        return []
    lines = [
        "",
        "### 各方向在对照集上的表现",
        "",
        "| 类别 | 参考框 | 采纳为该类 | 其中正确 | 采纳精确率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for cid, name in CLASSES.items():
        stats = row["classes"][str(cid)]
        p = f"{stats['precision']:.2%}" if stats["predicted"] else "—"
        lines.append(f"| {name} | {stats['count']} | {stats['predicted']} | {stats['correct']} | {p} |")
    lines += [
        "",
        f"对照集有 {row['total']} 个框，采纳 {row['accepted']} 个，"
        f"覆盖率 {row['accepted'] / row['total']:.2%}。未采纳的框不计入正确数。",
    ]
    return lines


def preview(src, car, new, reason, dest):
    """Show full context and magnify one specific box, never a distorted crop."""
    with Image.open(src) as im:
        img = im.convert("RGB")
    x, y, w, h = car["box"]
    left, t, r, b = (
        (x - w / 2) * img.width,
        (y - h / 2) * img.height,
        (x + w / 2) * img.width,
        (y + h / 2) * img.height,
    )
    dx, dy = (r - left) * 0.15, (b - t) * 0.15
    crop = img.crop(
        (
            max(0, floor(left - dx)),
            max(0, floor(t - dy)),
            min(img.width, ceil(r + dx)),
            min(img.height, ceil(b + dy)),
        )
    )
    context = img.copy()
    context.thumbnail((640, 440))
    scale = context.width / img.width
    ImageDraw.Draw(context).rectangle(
        (left * scale, t * scale, r * scale, b * scale), outline="#ffb93b", width=3
    )
    s = min(336 / crop.width, 426 / crop.height)
    crop = crop.resize(
        (max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.Resampling.BICUBIC
    )
    page = Image.new("RGB", (1016, 502), "#141a22")
    page.paste(context, ((652 - context.width) // 2, 43 + (446 - context.height) // 2))
    page.paste(crop, (654 + (350 - crop.width) // 2, 43 + (446 - crop.height) // 2))
    draw = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    title = f"{CLASSES[car['old']]} -> {CLASSES[new]}   |  {reason}   |  {r - left:.0f} x {b - t:.0f} px  |  line {car['line']}"
    draw.text((12, 12), title, fill="#f1f5ff", font=font)
    dest.parent.mkdir(exist_ok=True, parents=True)
    page.save(dest, quality=82)
