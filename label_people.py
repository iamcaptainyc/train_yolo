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

from label_obstacles import append_predictions, prediction_rows
from merge_yolo_ids import SPLITS, atomic_text, images_for, label_for, load_dataset, validate_label
from visualize_yolo import load_font, render_image


def person_id(names, used, requested=None):
    matches = [cid for cid,name in names.items() if name.strip().casefold() == 'person']
    if len(matches) > 1:
        raise ValueError('Input has multiple person IDs; resolve them before adding labels')
    if requested is not None and requested < 0:
        raise ValueError('--person-id must be nonnegative')
    if matches:
        if requested is not None and requested != matches[0]:
            raise ValueError(f'Existing person ID is {matches[0]}; do not create a second one')
        return matches[0]
    target = max(names)+1 if requested is None else requested
    if used[target]:
        raise ValueError(f'ID {target} is already used by {names[target]!r}; original IDs cannot be overwritten')
    return target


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
    names = dict(source['names'])
    if target_id not in names or names[target_id].strip().casefold() != 'person':
        names[target_id] = 'person'
    padding = [cid for cid in range(max(names)+1) if cid not in names]
    names = {cid:names.get(cid,f'reserved_{cid}') for cid in range(max(names)+1)}
    model_names = dict(enumerate(model.names)) if isinstance(model.names,list) else model.names
    matches = [int(cid) for cid,name in model_names.items() if str(name).strip().casefold() == 'person']
    if len(matches) != 1:
        raise ValueError('Model must contain exactly one person class')
    mapping = {matches[0]:target_id}
    with args.weights.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    state = json.loads(json.dumps({'version':1, 'source_yaml':str(source['yaml']), 'names':names,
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
    stats = {split:Counter(images=0,original_boxes=0,original_person_boxes=0,added_person_boxes=0,
                           images_with_added_people=0,duplicates_skipped=0,preview_images=0) for split in SPLITS}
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
        row.update(images=1,original_boxes=sum(counts.values()),original_person_boxes=counts[target_id],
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
    total = Counter()
    for row in stats.values():
        total.update(row)
    report = {'settings':state,'splits':stats,'total':total,'attempt':attempt,'issues':issues,
              'padding_ids':padding,'completed':not issues,
              'label_rule':'all original labels unchanged + deduplicated person predictions only'}
    atomic_text(output/'data.yaml',yaml.safe_dump(config,sort_keys=False))
    atomic_text(output/'report.json',json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    lines = ['# 人框补充伪标注报告','',
             f'图片 **{total["images"]:,}** 张；新增人框 **{total["added_person_boxes"]:,}** 个；'
             f'新增人框的图片 **{total["images_with_added_people"]:,}** 张。','',
             f'person 的目标 ID 为 {target_id}。全部原框及其坐标文本保留；只提取模型 person 预测，其他预测丢弃。',
             '', '| 划分 | 图片 | 原框 | 原人框 | 新增人框 | 最终人框 | 新增人框图片 | 审核预览 | 重复预测跳过 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for split,row in [*stats.items(),('合计',total)]:
        lines.append(f'| {split} | {row["images"]:,} | {row["original_boxes"]:,} | {row["original_person_boxes"]:,} | '
                     f'{row["added_person_boxes"]:,} | {row["original_person_boxes"]+row["added_person_boxes"]:,} | '
                     f'{row["images_with_added_people"]:,} | {row["preview_images"]:,} | {row["duplicates_skipped"]:,} |')
    lines += ['', '仅实际新增人框的图片保存到 preview/person，每张图绘制全部原有框和新增框。',
              '新增框的坐标、置信度、原图与预览路径见 added_people.csv；异常见 report.json。',
              '未检出不等于没有人；新增框为模型预测，需要审核。原图和原标签不修改，图片硬链接，划分沿用输入。',
              f'未完成项 {len(issues)}；中断或有异常时重跑原命令，已缓存预测可复用。']
    atomic_text(output/'REPORT.md','\n'.join(lines)+'\n')
    if not issues:
        marker.unlink()
    print(f'Added {total["added_person_boxes"]} person boxes in {total["images_with_added_people"]} images.\n'
          f'Report: {output/"REPORT.md"}\nReview: {preview}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--weights',type=Path,default=Path('weights/yolo11x.pt'),help='Existing local YOLO11x checkpoint; never auto-download')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--person-id',type=int,help='Use existing person ID by default; otherwise append a new ID. Explicit unused IDs are allowed.')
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
