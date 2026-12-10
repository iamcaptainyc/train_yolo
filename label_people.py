"""Append person pseudo-labels only, retaining every original image, split, ID and box."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from filelock import FileLock
from tqdm import tqdm
import yaml

from label_obstacles import append_predictions, fixed_names, prediction_rows
from merge_yolo_ids import SPLITS, atomic_text, images_for, label_for, load_dataset, validate_label
from visualize_yolo import load_font, render_image


def person_id(names, used, requested=None):
    canonical = fixed_names()
    if requested not in (None, 0):
        raise ValueError('The fixed 46-class schema requires person ID 0; omit --person-id or use 0')
    for cid, count in used.items():
        if count and (cid not in canonical or names[cid].strip().casefold() != canonical[cid]):
            raise ValueError(f'ID {cid} is already used by {names[cid]!r}, but the fixed 46-class schema '
                             f'requires {canonical.get(cid, "no such ID")!r}; remap the source first')
    return 0


def empty_class_stats(names):
    return {cid: {split: Counter(images=0, boxes=0) for split in SPLITS} for cid in names}


def count_labels(stats, class_stats, split, counts):
    stats[split].update(images=1, boxes=sum(counts.values()), negative_images=int(not counts))
    for cid, count in counts.items():
        if count:
            class_stats[cid][split].update(images=1, boxes=count)


def save_reports(output, report, names, class_stats):
    total = Counter()
    for row in report['splits'].values():
        total.update(row)
    report['total'] = total
    report['classes'] = []
    for cid, name in names.items():
        counts = class_stats[cid]
        report['classes'].append({'id': cid, 'name': name, 'splits': counts,
                                  'images': sum(row['images'] for row in counts.values()),
                                  'boxes': sum(row['boxes'] for row in counts.values())})
    present = sum(row['boxes'] > 0 for row in report['classes'])
    report['summary'] = {'class_count': len(names), 'present_class_count': present,
                         'images': total['images'], 'negative_images': total['negative_images'],
                         'boxes': total['boxes']}
    lines = ['# 数据集标注统计报告', '',
             f'定义类别 **{len(names)}** 类，实际有标注 **{present}** 类；图片 **{total["images"]:,}** 张，'
             f'负样本 **{total["negative_images"]:,}** 张，标注框 **{total["boxes"]:,}** 个。', '',
             '## 数据集划分', '', '| 划分 | 图片数 | 负样本数 | 标注框数 |',
             '| --- | ---: | ---: | ---: |']
    for split, row in [*report['splits'].items(), ('合计', total)]:
        lines.append(f'| {split} | {row["images"]:,} | {row["negative_images"]:,} | {row["boxes"]:,} |')
    lines += ['', '## 完整类别统计', '',
              '图片数指包含该类标注的图片数，同一图片有多个同类框也只计一张；多类别图片会分别计入各类，'
              '所以各类图片数之和不等于数据集总图片数。空标签计为负样本，零样本类别也列出。', '',
              '| ID | 类别 | train图片 | train框 | val图片 | val框 | test图片 | test框 | 总图片 | 总框 |',
              '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in report['classes']:
        values = [row['splits'][split][key] for split in SPLITS for key in ('images', 'boxes')]
        values += [row['images'], row['boxes']]
        lines.append(f'| {row["id"]} | {row["name"]} | ' + ' | '.join(f'{n:,}' for n in values) + ' |')
    if 'added_person_boxes' in total:
        people = next(item for item in report['classes'] if item['name'] == 'person')
        lines += ['', '## 人框补标过程记录', '',
                  '| 划分 | 原框 | 原人框 | 新增人框 | 最终人框 | 新增人框图片 | 审核预览 | 重复预测跳过 |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for split, row in [*report['splits'].items(), ('合计', total)]:
            final_people = people['boxes'] if split == '合计' else people['splits'][split]['boxes']
            values = [row.get('original_boxes', 0), row.get('original_person_boxes', 0),
                      row.get('added_person_boxes', 0), final_people, row.get('images_with_added_people', 0),
                      row.get('preview_images', 0), row.get('duplicates_skipped', 0)]
            lines.append(f'| {split} | ' + ' | '.join(f'{n:,}' for n in values) + ' |')
        lines += ['', '补标过程记录沿用上次保存的记录；完整类别与划分统计反映当前输出标签。',
                  '新增人框图片的全部标注预览见 preview/person；新增框明细见 added_people.csv。']
    lines += ['', f'未完成项 {len(report.get("issues", []))}，异常详情见 report.json。',
              '统计范围为 data.yaml 指定的划分；未标注的真实目标不计入统计，伪标注需要审核。']
    atomic_text(output/'report.json', json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    atomic_text(output/'REPORT.md', '\n'.join(lines)+'\n')


def report_only(output):
    """Recount existing final labels without weights, inference, or image decoding."""
    output = output.expanduser().resolve()
    source = load_dataset(output)
    path = output/'report.json'
    report = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {'issues': []}
    stats = {split: Counter(report.get('splits', {}).get(split, {})) for split in SPLITS}
    # Preserve saved inference history; recount dataset totals from final labels.
    for row in stats.values():
        for key in ('images', 'boxes', 'negative_images'):
            row[key] = 0
    class_stats = empty_class_stats(source['names'])
    for split in SPLITS:
        for image in tqdm(images_for(source, split), desc=f'Count labels {split}', unit='img'):
            _, counts = validate_label(label_for(image), source)
            count_labels(stats, class_stats, split, counts)
    report['splits'] = stats
    save_reports(output, report, source['names'], class_stats)
    print(f'Report updated: {output/"REPORT.md"}; no inference or label changes.')
    return report


def generate(args, model):
    source = load_dataset(args.data)
    output = args.output.expanduser().resolve()
    for root in (source['root'], source['yaml'].parent):
        if output == root or output in root.parents or root in output.parents:
            raise ValueError('Use a separate output directory outside the source dataset')
    records, used, seen = [], Counter(), set()
    # Read original labels once, before creating output; in particular check ID collisions.
    for split in SPLITS:
        for image in images_for(source, split):
            token = (split,str(image))
            if token in seen:
                raise ValueError(f'Duplicate image entry: {image}')
            seen.add(token)
            raw, counts = validate_label(label_for(image), source)
            stat = image.stat()
            if not stat.st_size:
                raise ValueError(f'Empty image: {image}')
            signature = hashlib.sha256(raw+str((stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)).encode()).hexdigest()
            records.append((split,image,raw,counts,signature))
            used.update(counts)
    if not records:
        raise ValueError('No images in input splits')
    target_id = person_id(source['names'], used, args.person_id)
    names = fixed_names()
    padding = []
    model_names = dict(enumerate(model.names)) if isinstance(model.names,list) else model.names
    matches = [int(cid) for cid,name in model_names.items() if str(name).strip().casefold() == 'person']
    if len(matches) != 1:
        raise ValueError('Model must contain exactly one person class')
    mapping = {matches[0]:target_id}
    with args.weights.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    state = json.loads(json.dumps({'version':2, 'source_yaml':str(source['yaml']), 'names':names,
        'person_id':target_id, 'model_person_id':matches[0], 'weights_sha256':digest,
        'conf':args.conf, 'iou':args.iou, 'duplicate_iou':args.duplicate_iou, 'max_det':args.max_det,
        'imgsz':args.imgsz, 'batch':args.batch, 'device':args.device, 'preview_size':args.preview_size}))
    state_path = output/'people_state.json'
    if output.exists() and any(output.iterdir()):
        if not state_path.is_file() or json.loads(state_path.read_text(encoding='utf-8')) != state:
            raise ValueError('Output settings differ; use a new output directory')
    output.mkdir(parents=True,exist_ok=True)
    atomic_text(state_path,json.dumps(state,ensure_ascii=False,indent=2)+'\n')
    marker = output/'INCOMPLETE.txt'
    atomic_text(marker,'Person label/review generation incomplete; rerun the same command.\n')
    preview = output/'preview/person'
    preview.mkdir(parents=True,exist_ok=True)
    font = load_font()
    stats = {split:Counter(images=0,boxes=0,negative_images=0,original_boxes=0,original_person_boxes=0,added_person_boxes=0,
                           images_with_added_people=0,duplicates_skipped=0,preview_images=0) for split in SPLITS}
    class_stats = empty_class_stats(names)
    manifests, issues, attempt = {s:[] for s in SPLITS}, [], Counter()
    db = sqlite3.connect(output/'person_predictions.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS predictions(image TEXT PRIMARY KEY,signature TEXT,rows TEXT)')
    csv_path = output/'added_people.csv.part'

    def emit(record, predictions, writer, cache=True):
        split,image,raw,counts,signature = record
        content, added, duplicates = append_predictions(raw,predictions,args.duplicate_iou)
        token = hashlib.sha256(str(image).encode()).hexdigest()
        target = output/'images'/split/(token+image.suffix.lower())
        label = output/'labels'/split/(token+'.txt')
        target.parent.mkdir(parents=True,exist_ok=True)
        label.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if not os.path.samefile(target,image):
                raise ValueError(f'Existing output image is not the source hardlink: {target}')
        else:
            os.link(image,target)
        temporary = label.with_suffix('.txt.part')
        temporary.write_bytes(content)
        temporary.replace(label)
        if cache:
            with db:
                db.execute('INSERT OR REPLACE INTO predictions VALUES (?,?,?)',
                           (str(image),signature,json.dumps(predictions)))
        row = stats[split]
        final_counts = counts.copy()
        final_counts.update(int(box[0]) for box in added)
        count_labels(stats, class_stats, split, final_counts)
        row.update(original_boxes=sum(counts.values()),original_person_boxes=counts[target_id],
                   added_person_boxes=len(added),images_with_added_people=int(bool(added)),
                   duplicates_skipped=duplicates)
        manifests[split].append(f'./images/{split}/{target.name}\n')
        review = preview/f'{split}_{token}.jpg'
        if added:
            all_boxes = [(int(fields[0]),*map(float,fields[1:])) for line in content.decode('utf-8-sig').splitlines()
                         if (fields := line.split())]
            annotated = None
            part = review.with_suffix('.jpg.part')
            try:
                annotated = render_image(image,all_boxes,names,font,max_size=args.preview_size)
                annotated.save(part,format='JPEG',quality=78,optimize=True)
                part.replace(review)
                row['preview_images'] += 1
            except (OSError,ValueError) as exc:
                issues.append({'split':split,'image':str(image),'stage':'preview','error':str(exc)})
            finally:
                if annotated is not None:
                    annotated.close()
                part.unlink(missing_ok=True)
            for cid,x,y,w,h,confidence in added:
                writer.writerow([split,str(image),str(target),str(label),str(review),cid,confidence,x,y,w,h])
        elif review.exists():
            review.unlink()  # Only this generated preview can be stale after input changes.

    def infer(batch,writer):
        try:
            results = list(model.predict(source=[str(row[1]) for row in batch], classes=matches,
                conf=args.conf,iou=args.iou,imgsz=args.imgsz,batch=args.batch,device=args.device,
                max_det=args.max_det,verbose=False,save=False))
        except Exception as exc:
            if len(batch) > 1:
                for record in batch:
                    infer([record],writer)
            else:
                record = batch[0]
                issues.append({'split':record[0],'image':str(record[1]),'stage':'inference','error':str(exc)})
                emit(record,[],writer,cache=False)  # Preserve all originals even on inference failure.
            return
        if len(results) != len(batch):
            raise ValueError('Prediction count does not match input batch')
        for record,result in zip(batch,results):
            if Path(result.path).resolve() != record[1].resolve():
                raise ValueError(f'Prediction/image mismatch: {result.path}')
            try:
                predictions = prediction_rows(result,mapping,args.conf)
            except ValueError as exc:
                issues.append({'split':record[0],'image':str(record[1]),'stage':'prediction','error':str(exc)})
                emit(record,[],writer,cache=False)
                continue
            emit(record,predictions,writer)
            attempt['inferred_images'] += 1

    try:
        with csv_path.open('w',newline='',encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['split','source_image','output_image','output_label','preview',
                             'person_id','confidence','x','y','w','h'])
            pending = []
            for record in tqdm(records,desc='Append person labels',unit='img'):
                cached = db.execute('SELECT signature,rows FROM predictions WHERE image=?',(str(record[1]),)).fetchone()
                if cached and cached[0] == record[4]:
                    predictions = json.loads(cached[1])
                    if any(len(row) != 6 or row[0] != target_id for row in predictions):
                        raise ValueError(f'Invalid person prediction cache: {record[1]}')
                    emit(record,predictions,writer)
                    attempt['cached_images'] += 1
                else:
                    pending.append(record)
                    if len(pending) >= args.batch:
                        infer(pending,writer)
                        pending.clear()
            if pending:
                infer(pending,writer)
    finally:
        db.close()
    csv_path.replace(output/'added_people.csv')
    config = {'path':output.as_posix(),'nc':len(names),'names':names}
    for split in SPLITS:
        atomic_text(output/f'{split}.txt',''.join(manifests[split]))
        if source['config'].get(split) or manifests[split]:
            config[split] = f'{split}.txt'
    report = dict(settings=state,splits=stats,attempt=attempt,issues=issues,
                  padding_ids=padding,completed=not issues,
                  label_rule='all original labels unchanged + deduplicated person predictions only')
    atomic_text(output/'data.yaml',yaml.safe_dump(config,sort_keys=False))
    save_reports(output, report, names, class_stats)
    total = report['total']
    if not issues:
        marker.unlink()
    print(f'Added {total["added_person_boxes"]} person boxes in {total["images_with_added_people"]} images.\n'
          f'Report: {output/"REPORT.md"}\nReview: {preview}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--report-only',action='store_true',help='Only recount labels in --output and update reports; no model or weights needed')
    parser.add_argument('--weights',type=Path,default=Path('weights/yolo11x.pt'),help='Existing local YOLO11x checkpoint; never auto-download')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--person-id',type=int,choices=[0],help='Person ID is always 0 in the fixed 46-class schema (default).')
    parser.add_argument('--conf',type=float,default=.5)
    parser.add_argument('--iou',type=float,default=.7)
    parser.add_argument('--duplicate-iou',type=float,default=.5)
    parser.add_argument('--imgsz',type=int,default=640)
    parser.add_argument('--batch',type=int,default=16)
    parser.add_argument('--device',default='0')
    parser.add_argument('--max-det',type=int,default=300)
    parser.add_argument('--preview-size',type=int,default=960)
    args = parser.parse_args()
    try:
        if args.report_only:
            with FileLock(str(args.output)+'.lock',timeout=0):
                report_only(args.output)
            return
        if args.data is None:
            raise ValueError('--data is required unless --report-only is used')
        if not args.weights.is_file():
            raise ValueError(f'Local weights missing: {args.weights}; place yolo11x.pt here or pass --weights. Nothing downloaded.')
        if any(not 0 < value <= 1 for value in (args.conf,args.iou,args.duplicate_iou)) or min(args.imgsz,args.batch,args.max_det,args.preview_size) < 1:
            raise ValueError('Thresholds must be in (0,1]; sizes, batch and max-det must be positive')
        from ultralytics import YOLO
        model = YOLO(str(args.weights.resolve()))
        if model.task != 'detect':
            raise ValueError('Detection weights required')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(args.output)+'.lock',timeout=0):
            report = generate(args,model)
        if not report['completed']:
            parser.exit(1,'Labels/report saved; outstanding inference or preview errors are listed in report.json. Rerun to retry.\n')
    except KeyboardInterrupt:
        parser.exit(130,'\nInterrupted; rerun the same command to resume. Original dataset unchanged.\n')
    except (ValueError,OSError,RuntimeError,ImportError,sqlite3.DatabaseError,yaml.YAMLError) as exc:
        parser.exit(1,f'Error: {exc}\n')


if __name__ == '__main__':
    main()
