"""Complete official labels for a fixed local Open Images image set. No network calls."""
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from filelock import FileLock
from tqdm import tqdm
import yaml

from animal_sampling import compile_policy, key
from merge_yolo_ids import SPLITS, UniqueKeyLoader, images_for, label_for, load_dataset, validate_label

ROOT = Path(__file__).resolve().parent


class CarModelError(RuntimeError):
    """A configuration/load fault must stop export, not look like bad car images."""


class LocalCarPredictor:
    """Hash the local checkpoint now; only load torch/the GPU on a cache miss."""
    def __init__(self, weights, device, batch):
        from vehicle_pose import checkpoint_digest
        self.weights, self.device, self.batch = weights, device, batch
        self.digest = checkpoint_digest(weights)
        self.model = None

    def predict(self, crops):
        if self.model is None:
            try:
                from vehicle_pose import CFVPredictor
                self.model = CFVPredictor(self.weights, self.device, self.batch)
            except (ImportError, ValueError, RuntimeError, OSError) as exc:
                raise CarModelError(f'Could not load local CFV model: {exc}') from exc
        return self.model.predict(crops)


def add_car_views(car_boxes, records, matched, predictor, cache, angles_path, unmapped_path, batch, unmapped):
    from PIL import Image
    from vehicle_pose import angle_class
    counts, issues = Counter(), []
    pending, crops = [], []
    with FileLock(str(cache)+'.lock', timeout=0), closing(sqlite3.connect(cache)) as db, \
            angles_path.open('w', newline='', encoding='utf-8') as angle_stream, \
            unmapped_path.open('a', newline='', encoding='utf-8') as bad_stream:
        db.execute('CREATE TABLE IF NOT EXISTS angles(signature TEXT PRIMARY KEY, angle REAL NOT NULL)')
        writer, bad_writer = csv.writer(angle_stream), csv.writer(bad_stream)
        writer.writerow(['official_split','image_id','output_split','source_image','x','y','w','h',
                         'angle_degrees','target_class','target_id','cached'])

        def failed(item, error):
            identifier, box, evidence, signature = item
            unmapped['Car', 'car_pose_failed'] += 1
            counts['failed_boxes'] += 1
            bad_writer.writerow([*evidence, f'car_pose_failed: {error}'])
            issues.append({'image':str(records[identifier]['image']), 'bbox':box, 'error':str(error)})

        def emit(item, angle, cached=False):
            identifier, box, evidence, signature = item
            angle = float(angle)
            if not math.isfinite(angle) or not 0 <= angle <= 360:
                raise ValueError('Invalid continuous car angle')
            target = angle_class(angle)
            target_id = {'car_head':1, 'car_tail':2, 'car_side':3}[target]
            with db:
                db.execute('INSERT OR REPLACE INTO angles VALUES (?,?)', (signature, angle))
            matched[identifier].add((target, *box))
            writer.writerow([*evidence[:4], *box, f'{angle:.8f}', target, target_id, int(cached)])
            counts['cached_boxes' if cached else 'predicted_boxes'] += 1
            counts[target] += 1

        def flush():
            if not pending:
                return
            try:
                values = predictor.predict(crops)
                if len(values) != len(pending):
                    raise ValueError('Wrong number of car angles')
                values = [float(angle) for angle in values]
                if any(not math.isfinite(a) or not 0 <= a <= 360 for a in values):
                    raise ValueError('Invalid continuous car angle')
            except CarModelError:
                raise
            except Exception:
                # A single faulty crop need not discard valid annotations on its image.
                for item, crop in zip(pending, crops):
                    try:
                        value = predictor.predict([crop])
                        if len(value) != 1:
                            raise ValueError('Wrong number of car angles')
                        angle = float(value[0])
                        if not math.isfinite(angle) or not 0 <= angle <= 360:
                            raise ValueError('Invalid continuous car angle')
                    except CarModelError:
                        raise
                    except Exception as exc:
                        failed(item, exc)
                    else:
                        emit(item, angle)
            else:
                for item, angle in zip(pending, values):
                    emit(item, angle)
            pending.clear()
            for crop in crops:
                crop.close()
            crops.clear()

        for identifier, boxes in tqdm(car_boxes.items(), desc='Classify official Car views', unit='img'):
            image = records[identifier]['image']
            stat = image.stat()
            uncached = []
            for box, evidence in boxes.items():
                signature = hashlib.sha256(json.dumps([
                    'cfv-rgb-linear224-tensor01-v1', predictor.digest, str(image),
                    stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, box]).encode()).hexdigest()
                item = (identifier, box, evidence, signature)
                previous = db.execute('SELECT angle FROM angles WHERE signature=?', (signature,)).fetchone()
                if previous and math.isfinite(previous[0]) and 0 <= previous[0] <= 360:
                    emit(item, previous[0], cached=True)
                else:
                    uncached.append(item)
            if not uncached:
                continue
            try:
                with Image.open(image) as original:
                    pixels = original.convert('RGB')  # Keep stored pixel coordinates; no independent EXIF transform.
            except (OSError, ValueError) as exc:
                for item in uncached:
                    failed(item, exc)
                continue
            try:
                width, height = pixels.size
                for item in uncached:
                    x, y, w, h = item[1]
                    bounds = (max(0,math.floor((x-w/2)*width)), max(0,math.floor((y-h/2)*height)),
                              min(width,math.ceil((x+w/2)*width)), min(height,math.ceil((y+h/2)*height)))
                    pending.append(item)
                    crops.append(pixels.crop(bounds))
                    if len(pending) >= batch:
                        flush()
            finally:
                pixels.close()
        flush()
    return dict(counts), issues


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


def complete_local_annotations(args, car_predictor=None):
    if not args.images_from:
        raise ValueError('--complete-labels requires --images-from: the existing YOLO dataset to keep')
    if args.classes:
        raise ValueError('Do not use --classes with --complete-labels; images come from --images-from')
    car_weights = getattr(args, 'car_pose_weights', None)
    car_batch = getattr(args, 'car_batch', 32)
    if car_batch < 1:
        raise ValueError('Car batch size must be positive')
    if car_weights is not None:
        car_weights = Path(car_weights).expanduser().resolve()
        if not car_weights.is_file():
            raise ValueError(f'Local car pose weights not found (nothing downloaded): {car_weights}')
        if car_predictor is None:
            car_predictor = LocalCarPredictor(car_weights, getattr(args, 'car_device', 'cpu'), car_batch)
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
    car_boxes = defaultdict(dict)
    car_counts, car_issues = {}, []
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
                        if key(raw_name) == 'car' and car_predictor is not None:
                            box = ((left+right)/2, (top+bottom)/2, right-left, bottom-top)
                            car_boxes[official_split, image_id].setdefault(box, evidence)
                            continue
                        if mapped is None:
                            unmapped[raw_name, reason] += 1
                            bad_writer.writerow([*evidence, reason])
                            continue
                        matched[official_split, image_id].add((mapped, (left+right)/2, (top+bottom)/2, right-left, bottom-top))
        if car_predictor is not None:
            car_counts, car_issues = add_car_views(car_boxes, records, matched, car_predictor,
                meta/'openimages_car_angles.sqlite', staging/'car_angles.csv', staging/'unmapped_boxes.csv',
                car_batch, unmapped)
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
                  'car_orientation': {'enabled':car_predictor is not None,
                                      'weights_sha256':car_predictor.digest if car_predictor is not None else None,
                                      'counts':car_counts, 'issues':car_issues,
                                      'box_source':'official Car bbox; class from continuous CFV azimuth'},
                  'identical_bird_eagle_boxes_resolved':hierarchy_duplicates, 'local_metadata_files':metadata,
                  'image_selection':'exact existing dataset; no new image downloads; original splits preserved',
                  'coverage':'Available official boxes; optional Car orientation pseudo-labels; not exhaustive 46-class coverage'}
        config = {'path':destination.as_posix(), **{split:f'images/{split}' for split in SPLITS if output_images[split]},
                  'nc':46, 'names':names}
        (staging/'data.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        (staging/'bbox_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        lines = ['# OpenImages 46类官方框补齐报告', '',
                 f'图片 {len(records):,} 张，标签表46类；固定原图片集合和划分，不下载图片。',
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
        if car_predictor is not None:
            lines += ['', '## 车辆方向伪标注', '',
                      '整车框坐标使用 OpenImages 官方框，仅方向类别为 CFV 模型预测；其他已导出类别仍使用官方框。',
                      '绝对方位角≤45°为 car_head=1，≥135°为 car_tail=2，其余为 car_side=3。', '',
                      '| 车头框 | 车尾框 | 侧面框 | 本次推理框 | 缓存框 | 失败框 |', '| ---: | ---: | ---: | ---: | ---: | ---: |',
                      '| '+' | '.join(str(car_counts.get(name,0)) for name in
                                      ('car_head','car_tail','car_side','predicted_boxes','cached_boxes','failed_boxes'))+' |',
                      '', '逐框角度、原图、官方框坐标和输出 ID 见 car_angles.csv；失败框仍记录在 unmapped_boxes.csv。']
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
                if key(raw_name) == 'car' and car_predictor is not None:
                    writer.writerow([mid, raw_name, 'car_head/car_tail/car_side', '1/2/3', 'continuous_azimuth_pseudo_label'])
                else:
                    writer.writerow([mid, raw_name, mapped or '', ids.get(mapped,''), reason or ''])
        staging.rename(destination)
    print(f'Completed {len(records):,} existing images: {destination / "data.yaml"}\nReport: {destination / "REPORT.md"}')
    return report
