"""Use local detection weights to produce six obstacle classes with fixed 46-class IDs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3

from filelock import FileLock
from tqdm import tqdm
import yaml

from merge_yolo_ids import SPLITS, UniqueKeyLoader, atomic_text, images_for, label_for, load_dataset, validate_label

ROOT = Path(__file__).resolve().parent
OBSTACLES = ('manhole', 'guard_rail', 'traffic_cone', 'fire_hydrant', 'traffic_barrel', 'pothole')


def fixed_names():
    with (ROOT/'configs/coco_sentry46.yaml').open(encoding='utf-8') as stream:
        return yaml.load(stream, Loader=UniqueKeyLoader)['names']


def class_mapping(model, names):
    source = model.names
    source = dict(enumerate(source)) if isinstance(source, list) else source
    target = {name: cid for cid, name in names.items()}
    mapping = {}
    for name in OBSTACLES:
        matches = [int(cid) for cid, value in source.items() if value == name]
        if len(matches) != 1:
            raise ValueError(f'Model must have exactly one class named {name}; found {matches}')
        mapping[matches[0]] = target[name]
    return mapping


def box_iou(a, b):
    def edges(box):
        x, y, w, h = box
        return x-w/2, y-h/2, x+w/2, y+h/2
    al, at, ar, ab = edges(a)
    bl, bt, br, bb = edges(b)
    intersection = max(0., min(ar, br)-max(al, bl))*max(0., min(ab, bb)-max(at, bt))
    return intersection/(a[2]*a[3]+b[2]*b[3]-intersection) if intersection else 0.


def prediction_rows(result, mapping, threshold):
    rows = []
    if result.boxes is None:
        return rows
    for box in result.boxes:
        raw_class, confidence = float(box.cls.item()), float(box.conf.item())
        if not math.isfinite(raw_class) or not math.isfinite(confidence):
            raise ValueError('Non-finite class or confidence')
        if not raw_class.is_integer():
            raise ValueError('Non-integer predicted class')
        if int(raw_class) not in mapping or confidence < threshold:
            continue
        x, y, w, h = map(float, box.xywhn[0].tolist())
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError('Invalid predicted box')
        left, top, right, bottom = max(0., x-w/2), max(0., y-h/2), min(1., x+w/2), min(1., y+h/2)
        if right > left and bottom > top:
            rows.append([mapping[int(raw_class)], (left+right)/2, (top+bottom)/2,
                         right-left, bottom-top, confidence])
    return sorted(rows, key=lambda row: row[-1], reverse=True)


def append_predictions(raw, predictions, duplicate_iou):
    known = []
    for line in raw.decode('utf-8-sig').splitlines():
        if line.strip():
            values = line.split()
            known.append((int(values[0]), tuple(map(float, values[1:]))))
    added, duplicates = [], 0
    for cid, x, y, w, h, confidence in predictions:
        box = (x, y, w, h)
        if any(old_id == cid and box_iou(box, old_box) >= duplicate_iou for old_id, old_box in known):
            duplicates += 1
            continue
        known.append((cid, box))
        added.append([cid, x, y, w, h, confidence])
    # Preserve original label bytes/coordinates, adding a separator only when needed.
    content = raw
    if added:
        if content and not content.endswith((b'\n', b'\r')):
            content += b'\n'
        content += ''.join(f'{row[0]} ' + ' '.join(f'{v:.12g}' for v in row[1:5])+'\n' for row in added).encode()
    return content, added, duplicates


def generate(args, model):
    restore = getattr(args, 'restore_originals', False)
    output = args.output.expanduser().resolve()
    state_path = output/'pseudo_state.json'
    previous = None
    if restore:
        previous = json.loads(state_path.read_text(encoding='utf-8'))
        if previous.get('version') not in (1, 2) or previous.get('names') != {str(k): v for k, v in fixed_names().items()}:
            raise ValueError('Unrecognized cached settings or class names')
        if Path(previous['source_yaml']).resolve() != Path(args.data).resolve():
            # Also accept the original dataset directory as --data.
            if load_dataset(args.data)['yaml'] != Path(previous['source_yaml']).resolve():
                raise ValueError('Restore source must be the original source saved in pseudo_state.json')
        for key in ('imgsz', 'conf', 'iou', 'duplicate_iou', 'max_det', 'device', 'batch'):
            setattr(args, key, previous[key])
    source = load_dataset(args.data)
    names = fixed_names()
    if source['names'] != names:
        raise ValueError('Input names/IDs must exactly match configs/coco_sentry46.yaml (46 classes)')
    mapping = ({int(cid): target for cid, target in previous['mapping'].items()} if restore
               else class_mapping(model, names))
    if set(mapping.values()) != {cid for cid, name in names.items() if name in OBSTACLES}:
        raise ValueError('Cached class mapping must cover exactly the six obstacle classes')
    label_mode = 'append' if restore else getattr(args, 'label_mode', 'append')
    if label_mode not in ('append', 'replace'):
        raise ValueError('label_mode must be append or replace')
    if any(output == root or output in root.parents or root in output.parents
           for root in (source['root'], source['yaml'].parent)):
        raise ValueError('Output must be outside the input dataset')
    if restore:
        digest = previous['weights_sha256']
    else:
        with args.weights.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    state = {'version': 2, 'source_yaml': str(source['yaml']), 'weights_sha256': digest,
             'names': names, 'mapping': mapping, 'imgsz': args.imgsz, 'conf': args.conf,
             'iou': args.iou, 'duplicate_iou': args.duplicate_iou, 'max_det': args.max_det,
             'device': args.device, 'batch': args.batch, 'label_mode': label_mode}
    state = json.loads(json.dumps(state))
    if output.exists() and any(output.iterdir()):
        if not state_path.is_file() or (not restore and json.loads(state_path.read_text(encoding='utf-8')) != state):
            raise ValueError('Output exists with different settings; use a new output directory')
    records = []
    for split in SPLITS:
        seen = set()
        for image in images_for(source, split):
            if str(image) in seen:
                raise ValueError(f'Duplicate image in {split}: {image}')
            seen.add(str(image))
            records.append((split, image))
    if not records:
        raise ValueError('No input images')
    repair_records, repair_issues = {}, []
    if restore:
        # Check all cached source identities before changing any output label.
        # This reads text labels and file metadata only, never decodes images.
        cache_path = output/'predictions.sqlite'
        with sqlite3.connect(cache_path.as_uri()+'?mode=ro', uri=True) as cached_db:
            for split, image in tqdm(records, desc='Check restore inputs', unit='img'):
                cached = cached_db.execute('SELECT signature,rows FROM predictions WHERE image=?', (str(image),)).fetchone()
                if cached is None:
                    token = hashlib.sha256(str(image).encode()).hexdigest()
                    if (output/'images'/split/(token+image.suffix.lower())).exists():
                        raise ValueError(f'Missing prediction cache for an exported image: {image}')
                    repair_issues.append({'split': split, 'image': str(image),
                                          'error': 'No cached prediction; no inference performed during restore'})
                    continue
                raw, counts = validate_label(label_for(image), source)
                stat = image.stat()
                signature = hashlib.sha256(raw+str((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()
                if signature != cached[0]:
                    raise ValueError(f'Original image or labels changed; cannot safely reuse cached prediction: {image}')
                predictions = json.loads(cached[1])
                for row in predictions:
                    if (not isinstance(row, list) or len(row) != 6 or type(row[0]) is not int or row[0] not in mapping.values()
                            or not all(math.isfinite(v) for v in row)
                            or min(row[3:5]) <= 0 or not 0 <= row[5] <= 1
                            or min(row[1]-row[3]/2, row[2]-row[4]/2) < -1e-6
                            or max(row[1]+row[3]/2, row[2]+row[4]/2) > 1+1e-6):
                        raise ValueError(f'Invalid cached obstacle box: {image}')
                repair_records[(split, str(image))] = (raw, counts, signature, predictions)
        if not repair_records:
            raise ValueError('No cached predictions to restore')
    output.mkdir(parents=True, exist_ok=True)
    atomic_text(state_path, json.dumps(state, ensure_ascii=False, indent=2))
    marker = output/'INCOMPLETE.txt'
    atomic_text(marker, 'Obstacle pseudo-label generation incomplete; rerun the same command.\n')
    stats = {split: {'images': 0, 'images_with_added_obstacles': 0, 'new_obstacle_images': 0,
                     'negative_images': 0, 'duplicates_skipped': 0, 'original_boxes': Counter(),
                     'retained_original_boxes': Counter(), 'added_boxes': Counter(),
                     'class_images': Counter()} for split in SPLITS}
    manifests = {split: [] for split in SPLITS}
    issues, counters = repair_issues, Counter()
    obstacle_ids = set(mapping.values())
    db = sqlite3.connect(output/'predictions.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS predictions (image TEXT PRIMARY KEY, signature TEXT, rows TEXT)')

    def emit(record, predictions):
        split, image, raw, counts, signature = record
        retained = counts if label_mode == 'append' else Counter()
        content, added, duplicates = append_predictions(raw if label_mode == 'append' else b'',
                                                        predictions, args.duplicate_iou)
        token = hashlib.sha256(str(image).encode()).hexdigest()
        filename = token+image.suffix.lower()
        target = output/'images'/split/filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if not os.path.samefile(target, image):
                raise ValueError(f'Output image is not the source hardlink: {target}')
        else:
            os.link(image, target)
        label = output/'labels'/split/(token+'.txt')
        label.parent.mkdir(parents=True, exist_ok=True)
        # Atomic byte write keeps the original label text unchanged.
        temporary = label.with_suffix('.txt.part')
        temporary.write_bytes(content)
        temporary.replace(label)
        with db:
            db.execute('INSERT OR REPLACE INTO predictions VALUES (?,?,?)',
                       (str(image), signature, json.dumps(predictions)))
        added_counts = Counter(row[0] for row in added)
        total = retained+added_counts
        row = stats[split]
        row['images'] += 1
        row['images_with_added_obstacles'] += bool(added)
        row['new_obstacle_images'] += bool(added) and not bool(obstacle_ids & counts.keys())
        row['negative_images'] += not bool(total)
        row['duplicates_skipped'] += duplicates
        row['original_boxes'].update(counts)
        row['retained_original_boxes'].update(retained)
        row['added_boxes'].update(added_counts)
        row['class_images'].update(total.keys())
        manifests[split].append(f'./images/{split}/{filename}\n')

    def infer(batch):
        try:
            results = list(model.predict(source=[str(row[1]) for row in batch], imgsz=args.imgsz,
                          conf=args.conf, iou=args.iou, classes=list(mapping), device=args.device,
                          batch=args.batch, max_det=args.max_det, verbose=False, save=False))
        except Exception as exc:
            if len(batch) == 1:
                issues.append({'split': batch[0][0], 'image': str(batch[0][1]), 'error': str(exc)})
                return
            for row in batch:
                infer([row])
            return
        if len(results) != len(batch):
            raise ValueError('Prediction count does not match input images')
        for record, result in zip(batch, results):
            if Path(result.path).resolve() != record[1].resolve():
                raise ValueError(f'Prediction/image mismatch: {result.path} versus {record[1]}')
            try:
                predictions = prediction_rows(result, mapping, args.conf)
            except ValueError as exc:
                issues.append({'split': record[0], 'image': str(record[1]), 'error': str(exc)})
                continue
            emit(record, predictions)
            counters['inferred_images'] += 1

    try:
        pending = []
        for split, image in tqdm(records, desc='Add obstacle labels', unit='img'):
            if restore:
                prepared = repair_records.get((split, str(image)))
                if prepared is not None:
                    raw, counts, signature, predictions = prepared
                    emit((split, image, raw, counts, signature), predictions)
                    counters['cached_images'] += 1
                continue
            # Source label faults stop the run; they must not be silently dropped.
            raw, counts = validate_label(label_for(image), source)
            stat = image.stat()
            if not stat.st_size:
                issues.append({'split': split, 'image': str(image), 'error': 'Empty image'})
                continue
            signature = hashlib.sha256(raw+str((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()
            record = (split, image, raw, counts, signature)
            cached = db.execute('SELECT signature,rows FROM predictions WHERE image=?', (str(image),)).fetchone()
            if cached and cached[0] == signature:
                emit(record, json.loads(cached[1]))
                counters['cached_images'] += 1
            else:
                pending.append(record)
                if len(pending) >= args.batch:
                    infer(pending)
                    pending.clear()
        if pending:
            infer(pending)
    finally:
        db.close()
    if not sum(row['images'] for row in stats.values()):
        raise ValueError('No images exported; check model/environment and input images')
    for split in ('train', 'val'):
        if source['config'].get(split) and not stats[split]['images']:
            raise ValueError(f'No completed {split} images; rerun after fixing prediction failures')
    config = {'path': output.as_posix(), 'nc': 46, 'names': names}
    for split in SPLITS:
        atomic_text(output/f'{split}.txt', ''.join(manifests[split]))
        if stats[split]['images']:
            config[split] = f'{split}.txt'
    report = {'settings': state, 'source_images': len(records), 'splits': stats,
              'attempt': counters, 'issues': issues,
              'annotation_type': 'obstacle pseudo-labels only' if label_mode == 'replace'
              else 'original labels + obstacle pseudo-labels'}
    atomic_text(output/'report.json', json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    mode_note = ('输出标签仅含六类障碍物预测；源标签不改动，输出不保留任何原框。'
                 if label_mode == 'replace' else '保留全部原框，只追加六类障碍物预测。')
    lines = ['# 障碍物伪标注报告', '',
             f'输出 {sum(row["images"] for row in stats.values()):,} 张图片；标签表固定46类。',
             '', mode_note,
             '模型仅提取 manhole/guard_rail/traffic_cone/fire_hydrant/traffic_barrel/pothole。',
             '预测框不是人工确认标注；未检出不代表图中没有障碍物。追加模式在未检出时仍保留全部原框。', '',
             '| 划分 | 图片 | 有预测框的图片 | 新增障碍物图片（原无障碍物框） | 源框 | 保留原框 | 伪框 | 去重框 | 最终空标签图片 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for split, row in stats.items():
        lines.append(f'| {split} | {row["images"]:,} | {row["images_with_added_obstacles"]:,} | '
                     f'{row["new_obstacle_images"]:,} | {sum(row["original_boxes"].values()):,} | '
                     f'{sum(row["retained_original_boxes"].values()):,} | '
                     f'{sum(row["added_boxes"].values()):,} | {row["duplicates_skipped"]:,} | {row["negative_images"]:,} |')
    lines += ['', '| ID | 类别 | train 图片 | val 图片 | test 图片 | 源框 | 保留原框 | 新增伪框 | 最终框 |',
              '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for cid, name in names.items():
        before = sum(row['original_boxes'][cid] for row in stats.values())
        retained = sum(row['retained_original_boxes'][cid] for row in stats.values())
        added = sum(row['added_boxes'][cid] for row in stats.values())
        images = ' | '.join(f'{stats[split]["class_images"][cid]:,}' for split in SPLITS)
        lines.append(f'| {cid} | {name} | {images} | {before:,} | {retained:,} | {added:,} | {retained+added:,} |')
    lines += ['', f'跳过异常图片 {len(issues):,} 张，完整错误列表见 report.json。',
              '逐图预测缓存见 predictions.sqlite；中断后重跑同一命令，已完成且输入未变化的图片复用预测。',
              '图片硬链接，原始标签不修改，沿用输入划分。']
    atomic_text(output/'REPORT.md', '\n'.join(lines)+'\n')
    atomic_text(output/'data.yaml', yaml.safe_dump(config, sort_keys=False))
    marker.unlink()
    print(f'Finished: {output / "data.yaml"}\nStatistics: {output / "REPORT.md"}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Original dataset root or data.yaml')
    parser.add_argument('--weights', type=Path, help='Local trusted checkpoint (six-class or full 46-class model)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label-mode', choices=['replace', 'append'], default='append',
                        help='append: retain originals and add only obstacle predictions (default); replace: explicitly discard original labels')
    parser.add_argument('--restore-originals', action='store_true',
                        help='Restore original boxes in an existing output using its cached predictions; no model/weights needed')
    parser.add_argument('--conf', type=float, default=.5)
    parser.add_argument('--iou', type=float, default=.7, help='NMS IoU')
    parser.add_argument('--duplicate-iou', type=float, default=.5, help='Same-class IoU for ignoring duplicate additions')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--device', default='0')
    parser.add_argument('--max-det', type=int, default=300)
    args = parser.parse_args()
    try:
        if args.restore_originals:
            if args.label_mode != 'append':
                raise ValueError('--restore-originals requires append mode')
            if args.data is None:
                saved = json.loads((args.output/'pseudo_state.json').read_text(encoding='utf-8'))
                args.data = Path(saved['source_yaml'])
            with FileLock(str(args.output)+'.lock', timeout=0):
                generate(args, None)
            return
        if args.data is None or args.weights is None:
            parser.error('--data and --weights are required unless --restore-originals is used')
        if not args.weights.is_file():
            raise ValueError(f'Local weights do not exist: {args.weights}')
        if any(not 0 < value <= 1 for value in (args.conf, args.iou, args.duplicate_iou)) or min(args.imgsz, args.batch, args.max_det) < 1:
            raise ValueError('Thresholds must be in (0,1]; image size, batch and max-det must be positive')
        from ultralytics import YOLO
        model = YOLO(str(args.weights))
        if model.task != 'detect':
            raise ValueError('A detection checkpoint is required')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.output)+'.lock', timeout=0):
            generate(args, model)
    except KeyboardInterrupt:
        parser.exit(130, '\nInterrupted; rerun the same command to resume.\n')
    except (ValueError, OSError, RuntimeError, ImportError, sqlite3.DatabaseError, yaml.YAMLError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
