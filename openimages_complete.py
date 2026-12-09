"""Complete official labels for a fixed local Open Images image set. No network calls."""
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import re
import tempfile

from tqdm import tqdm
import yaml

from animal_sampling import compile_policy, key
from merge_yolo_ids import SPLITS, UniqueKeyLoader, images_for, label_for, load_dataset, validate_label

ROOT = Path(__file__).resolve().parent


def read_yaml(path):
    try:
        with Path(path).open(encoding='utf-8-sig') as stream:
            return yaml.load(stream, Loader=UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid YAML: {path}: {exc}') from exc


def mapper(config):
    names = read_yaml(ROOT/'configs/coco_sentry46.yaml')['names']
    target = set(names.values())
    rules = read_yaml(config)
    if not isinstance(rules, dict) or rules.keys()-{'mapping', 'unmapped'}:
        raise ValueError('Mapping config accepts mapping and unmapped only')
    overrides, blocked = rules.get('mapping', {}), rules.get('unmapped', {})
    if not isinstance(overrides, dict) or not isinstance(blocked, dict):
        raise ValueError('mapping and unmapped must be dictionaries')
    if any(not isinstance(raw, str) or not isinstance(value, str) or value not in target for raw, value in overrides.items()):
        raise ValueError('Mapping destinations must be names in the fixed 46-class table')
    if any(not isinstance(raw, str) or not isinstance(reason, str) or not reason for raw, reason in blocked.items()):
        raise ValueError('Unmapped entries must have class names and reasons')
    overrides = {key(raw): value for raw, value in overrides.items()}
    blocked = {key(raw): value for raw, value in blocked.items()}
    if overrides.keys() & blocked.keys():
        raise ValueError('A class cannot be both mapped and explicitly unmapped')
    catalog = json.loads((ROOT/'configs/animal_catalog.json').read_text(encoding='utf-8'))
    concepts = compile_policy(catalog, read_yaml(ROOT/'configs/camping19.yaml'))
    scoped = catalog.get('source_names', {}).get('openimages', {})

    def resolve(raw):
        normalized = key(raw)
        if normalized in blocked:
            return None, blocked[normalized]
        if normalized in overrides:
            return overrides[normalized], None
        if normalized in target:
            return normalized, None
        concept = scoped.get(normalized, normalized)
        if concept in concepts and concepts[concept][0] in target:
            return concepts[concept][0], None
        return None, 'no_reviewed_46_class_mapping'
    return names, resolve


def complete_local_annotations(args):
    if not args.images_from:
        raise ValueError('--complete-labels requires --images-from: the existing YOLO dataset to keep')
    if args.classes:
        raise ValueError('Do not use --classes with --complete-labels; images come from --images-from')
    root = args.output.expanduser().resolve()
    source = load_dataset(args.images_from)
    destination = (args.yolo_output or root/'yolo_complete46').expanduser().resolve()
    for directory in (root, source['root'], source['yaml'].parent):
        if destination == directory or destination in directory.parents:
            raise ValueError('Output must be a separate new dataset, not an input directory or its parent')
    if source['root'] in destination.parents or source['yaml'].parent in destination.parents:
        raise ValueError('Output must not be nested inside the input YOLO dataset')
    if destination.exists():
        raise ValueError(f'Use a new output directory: {destination}')
    names, resolve = mapper(args.mapping_config)
    ids = {name: cid for cid, name in names.items()}
    records, required = {}, defaultdict(set)
    before_images = {split: Counter() for split in SPLITS}
    before_boxes = {split: Counter() for split in SPLITS}
    raw_before = Counter()
    for split in SPLITS:
        for image in images_for(source, split):
            match = re.fullmatch(r'(?:(train|validation|test)_)?([0-9a-f]{16})', image.stem, re.I)
            if not match:
                raise ValueError(f'Cannot recover official Open Images ID from {image}; use its original YOLO export')
            official_split = (match[1] or {'train':'train', 'val':'validation', 'test':'test'}[split]).lower()
            image_id = match[2].lower()
            identifier = (official_split, image_id)
            if identifier in records:
                raise ValueError(f'Duplicate official image ID in the selected dataset: {identifier}')
            if not image.is_file() or not image.stat().st_size:
                raise ValueError(f'Missing or empty local image: {image}')
            _, counts = validate_label(label_for(image), source)
            present = set()
            for cid, count in counts.items():
                raw_name = source['names'][cid]
                raw_before[raw_name] += count
                mapped, _ = resolve(raw_name)
                if mapped is not None:
                    before_boxes[split][mapped] += count
                    present.add(mapped)
            before_images[split].update(present)
            records[identifier] = {'split':split, 'image':image}
            required[official_split].add(image_id)
    if not records:
        raise ValueError('No local input images')
    meta = root/'_metadata'
    class_path = meta/'boxable_classes.csv'
    paths = {split: meta/f'{split}_boxes.csv' for split in required}
    missing = [str(path) for path in [class_path, *paths.values()] if not path.is_file() or not path.stat().st_size]
    if missing:
        raise ValueError('Local official annotation files missing (nothing downloaded): '+', '.join(missing))
    official_names = {}
    with class_path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.reader(stream):
            if len(row) != 2 or row[0] in official_names:
                raise ValueError(f'Invalid or duplicate class entry in {class_path}: {row}')
            official_names[row[0]] = row[1]
    mappings = {mid: resolve(name) for mid, name in official_names.items()}
    matched = defaultdict(set)
    unmapped, excluded = Counter(), Counter()
    scanned = Counter()
    seen_official_images = set()
    after_images = {split: Counter() for split in SPLITS}
    after_boxes = {split: Counter() for split in SPLITS}
    output_images, empty = Counter(), Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ['official_split', 'image_id', 'output_split', 'source_image', 'label_mid',
              'official_class', 'xmin', 'ymin', 'xmax', 'ymax', 'reason']
    with tempfile.TemporaryDirectory(prefix='.openimages-complete-', dir=destination.parent) as temporary:
        staging = Path(temporary)/'dataset'
        staging.mkdir()
        with (staging/'unmapped_boxes.csv').open('w', newline='', encoding='utf-8') as bad, \
                (staging/'excluded_boxes.csv').open('w', newline='', encoding='utf-8') as special:
            bad_writer, excluded_writer = csv.writer(bad), csv.writer(special)
            bad_writer.writerow(fields)
            excluded_writer.writerow(fields)
            for official_split, path in paths.items():
                with path.open(newline='', encoding='utf-8-sig') as stream:
                    reader = csv.DictReader(stream)
                    required_columns = {'ImageID','LabelName','XMin','YMin','XMax','YMax'}
                    if not required_columns <= set(reader.fieldnames or []):
                        raise ValueError(f'Expected full official bbox CSV with coordinates: {path}')
                    for row in tqdm(reader, desc=f'Complete local {official_split} boxes', unit='rows'):
                        image_id = row['ImageID'].lower()
                        if image_id not in required[official_split]:
                            continue
                        record = records[official_split, image_id]
                        seen_official_images.add((official_split, image_id))
                        scanned[official_split] += 1
                        mid = row['LabelName']
                        raw_name = official_names.get(mid, mid)
                        coords = [row[name] for name in ('XMin','YMin','XMax','YMax')]
                        evidence = [official_split, image_id, record['split'], str(record['image']), mid, raw_name, *coords]
                        flags = [name for name in ('IsGroupOf','IsDepiction') if row.get(name) == '1']
                        if flags:
                            reason = '+'.join(flags)
                            excluded[reason] += 1
                            excluded_writer.writerow([*evidence, reason])
                            continue
                        try:
                            left, top, right, bottom = map(float, coords)
                            valid = all(math.isfinite(v) for v in (left,top,right,bottom)) and 0 <= left < right <= 1 and 0 <= top < bottom <= 1
                        except ValueError:
                            valid = False
                        if not valid:
                            excluded['invalid_official_coordinates'] += 1
                            excluded_writer.writerow([*evidence, 'invalid_official_coordinates'])
                            continue
                        mapped, reason = mappings.get(mid, (None, 'missing_class_description'))
                        if mapped is None:
                            unmapped[raw_name, reason] += 1
                            bad_writer.writerow([*evidence, reason])
                            continue
                        matched[official_split, image_id].add((mapped, (left+right)/2, (top+bottom)/2, right-left, bottom-top))
        hierarchy_duplicates = 0
        for identifier, record in tqdm(records.items(), desc='Write complete 46-class labels', unit='img'):
            boxes = matched.get(identifier, set())
            # Identical official Bird/Eagle boxes refer to the same object; prefer
            # the explicit class. Distinct boxes remain, even if they overlap.
            eagle_boxes = {box[1:] for box in boxes if box[0] == 'eagle'}
            removed = {box for box in boxes if box[0] == 'bird' and box[1:] in eagle_boxes}
            hierarchy_duplicates += len(removed)
            boxes = boxes-removed
            split, image = record['split'], record['image']
            target = staging/'images'/split/image.name
            label = staging/'labels'/split/image.with_suffix('.txt').name
            target.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            os.link(image, target)
            label.write_text(''.join(f'{ids[name]} '+ ' '.join(format(value,'.12g') for value in box)+'\n'
                                    for name, *box in sorted(boxes)), encoding='utf-8')
            after_boxes[split].update(box[0] for box in boxes)
            after_images[split].update({box[0] for box in boxes})
            output_images[split] += 1
            empty[split] += not bool(boxes)
        metadata = {str(path): {'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
                    for path in [class_path, *paths.values()]}
        no_rows = [{'official_split':identifier[0], 'image_id':identifier[1],
                    'source_image':str(record['image'])} for identifier, record in records.items()
                   if identifier not in seen_official_images]
        report = {'source_images_yaml':str(source['yaml']), 'metadata_root':str(meta), 'names':names,
                  'mapping_config':str(Path(args.mapping_config).resolve()), 'images_by_split':output_images,
                  'empty_labels_by_split':empty, 'before_images_by_class':before_images,
                  'before_boxes_by_class':before_boxes, 'after_images_by_class':after_images,
                  'after_boxes_by_class':after_boxes, 'original_raw_box_counts':raw_before,
                  'unmapped_classes':[{'class':name,'reason':reason,'boxes':n} for (name,reason),n in sorted(unmapped.items())],
                  'excluded_official_boxes':excluded, 'scanned_selected_image_rows':scanned,
                  'images_without_official_rows':no_rows,
                  'identical_bird_eagle_boxes_resolved':hierarchy_duplicates, 'local_metadata_files':metadata,
                  'image_selection':'exact existing dataset; no new image downloads; original splits preserved',
                  'coverage':'Available mappable official boxes only; no claim of exhaustive 46-class annotation'}
        config = {'path':destination.as_posix(), **{split:f'images/{split}' for split in SPLITS if output_images[split]},
                  'nc':46, 'names':names}
        (staging/'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        (staging/'bbox_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        lines = ['# OpenImages 46类官方框补齐报告', '',
                 f'图片 {len(records):,} 张，标签表46类；固定原图片集合和划分，不下载图片、不做伪标注。',
                 '', '空标签仅表示没有可映射的有效官方框，不代表图片中没有目标；官方漏标仍可能存在。', '',
                 '| 划分 | 图片 | 空标签 | 补齐前可映射框 | 补齐后框 |', '| --- | ---: | ---: | ---: | ---: |']
        for split in SPLITS:
            lines.append(f'| {split} | {output_images[split]:,} | {empty[split]:,} | {sum(before_boxes[split].values()):,} | {sum(after_boxes[split].values()):,} |')
        lines += ['', '| ID | 类别 | 前图片 | 后图片 | 前框 | 后框 | 框数变化 |', '| ---: | --- | ---: | ---: | ---: | ---: | ---: |']
        for cid, name in names.items():
            bimg = sum(before_images[s][name] for s in SPLITS)
            aimg = sum(after_images[s][name] for s in SPLITS)
            before = sum(before_boxes[s][name] for s in SPLITS)
            after = sum(after_boxes[s][name] for s in SPLITS)
            lines.append(f'| {cid} | {name} | {bimg:,} | {aimg:,} | {before:,} | {after:,} | {after-before:+,} |')
        lines += ['', '## 无法映射的官方类别', '', '| 原类别 | 原因 | 框数 |', '| --- | --- | ---: |']
        lines += [f'| {name.replace(chr(124), chr(92)+chr(124))} | {reason} | {n:,} |' for (name,reason),n in sorted(unmapped.items())]
        lines += ['', '逐框原图路径、类别、原坐标及原因见 unmapped_boxes.csv。群体、图绘和非法框见 excluded_boxes.csv。',
                  f'本地 bbox CSV 完全未出现的入选图片：{len(no_rows):,} 张，路径见 bbox_report.json 的 images_without_official_rows，不能将其视为确认负样本。',
                  f'同坐标 Bird/Eagle 框保留 Eagle、移除宽泛 Bird：{hierarchy_duplicates} 个。同类同坐标框去重。',
                  'Car 没有方向、Traffic light 没有方向/颜色时不强行映射；Pig 不直接当野猪，人体局部不当全身框。',
                  '本报告的前框数按原标签映射到46类统计；原始全部类别框数见 bbox_report.json 的 original_raw_box_counts。',
                  '来源及类别映射规则见 mapping.csv。']
        (staging/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        with (staging/'mapping.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['label_mid','official_class','target_class','target_id','reason'])
            for mid, raw_name in official_names.items():
                mapped, reason = mappings[mid]
                writer.writerow([mid, raw_name, mapped or '', ids.get(mapped,''), reason or ''])
        staging.rename(destination)
    print(f'Completed {len(records):,} existing images: {destination / "data.yaml"}\nReport: {destination / "REPORT.md"}')
    return report
