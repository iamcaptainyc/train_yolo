"""Configurable hierarchy projection and recursive fair whole-image sampling."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from fractions import Fraction
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import re
from tqdm import tqdm

from animal_index import connect, fingerprint, stamp
from merge_yolo_split import resplit


def key(name):
    return re.sub(r'[\s-]+','_',name.strip().casefold())


def compile_policy(catalog, policy):
    nodes = catalog['nodes']
    paths = {}
    for node in nodes:
        chain,seen,current = [],set(),node
        while current:
            if current in seen or current not in nodes:
                raise ValueError(f'Cyclic or missing catalog parent: {node}/{current}')
            seen.add(current); chain.append(current)
            current = nodes[current].get('parent')
        paths[node] = chain
    groups = policy['groups']
    if not groups or any(not re.fullmatch(r'[a-z][a-z0-9_]*',g) for g in groups):
        raise ValueError('Output groups must have English snake_case names')
    expanded = {}
    for group,rule in groups.items():
        members = list(rule.get('members',[]))
        if rule.get('member_tag'):
            tagged = [n for n,v in nodes.items() if rule['member_tag'] in v.get('tags',[])]
            if not tagged:
                raise ValueError(f'Unknown/empty member tag: {rule["member_tag"]}')
            # A tagged parent already includes all its descendants; do not award
            # additional root-member quotas simply because children carry tags too.
            tagged = [n for n in tagged if not any(a!=n and a in paths[n] for a in tagged)]
            members = list(dict.fromkeys(members+sorted(tagged)))
        excluded_nodes = set(rule.get('exclude', [])) | set(rule.get('exclude_exact', []))
        if not members or len(members)!=len(set(members)) or (set(members) | excluded_nodes)-nodes.keys():
            raise ValueError(f'Unknown/duplicate/empty members: {group}')
        if any(a!=b and a in paths[b] for a in members for b in members):
            raise ValueError(f'Overlapping ancestor/child members within {group}')
        expanded[group] = {**rule,'members':members}
    mapping = {}
    for node,chain in paths.items():
        matches = []
        for group,rule in expanded.items():
            if node in rule.get('exclude_exact', []) or set(chain)&set(rule.get('exclude',[])):
                continue
            for member in rule['members']:
                if member in chain:
                    # A self bucket keeps coarse source annotations distinct from children.
                    matches.append((group,tuple([group]+list(reversed(chain[:chain.index(member)+1]))+['@self'])))
        if len(matches)>1:
            raise ValueError(f'Concept assigned to multiple output groups: {node}')
        if matches:
            mapping[node] = matches[0]
    return mapping


def compile_source_members(rules, sources, nodes, mapping):
    if not isinstance(rules, dict) or not rules:
        raise ValueError('source_members must map indexed source names to non-empty lists of catalog concepts')
    unknown_sources = rules.keys()-{source['name'] for source in sources.values()}
    if unknown_sources:
        raise ValueError(f'Unknown or unindexed source_members names: {sorted(map(str, unknown_sources))}')
    for source, members in rules.items():
        if not isinstance(members, list) or not members or any(not isinstance(n, str) or n not in nodes for n in members):
            raise ValueError(f'source_members for {source} must list known catalog concepts')

    descendants = defaultdict(set)
    for concept in mapping:
        ancestor = concept
        while ancestor:
            descendants[ancestor].add(concept)
            ancestor = nodes[ancestor].get('parent')
    return {source: set().union(*(descendants[n] for n in members)) for source, members in rules.items()}


def pool(index, catalog, policy):
    lila_min_area = policy.get('lila_min_area', 1/16)
    if not 0 <= lila_min_area < 1:
        raise ValueError('LILA bbox area ratio must be >= 0 and < 1')
    min_box_area = policy.get('min_box_area')
    if min_box_area is not None:
        try:
            min_box_area = Fraction(str(min_box_area))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError('Invalid min_box_area; use a decimal or fraction') from exc
        if not 0 <= min_box_area < 1:
            raise ValueError('Box area ratio must be >= 0 and < 1')
    mapping = compile_policy(catalog,policy)
    area_classes = policy.get('min_box_area_classes')
    if area_classes is not None:
        if min_box_area is None:
            raise ValueError('--min-box-area-classes requires --min-box-area')
        if not isinstance(area_classes, list) or not area_classes or any(not isinstance(name, str) for name in area_classes):
            raise ValueError('min_box_area_classes must be a nonempty list of output class names')
        unknown = sorted(set(area_classes) - policy['groups'].keys())
        if unknown:
            raise ValueError(f'Unknown output classes for --min-box-area-classes: {", ".join(unknown)}')
    db = connect(index)
    try:
        sources = {r['id']:dict(r) for r in db.execute('SELECT * FROM sources ORDER BY name')}
        source_members = None
        if 'source_members' in policy:
            source_members = compile_source_members(policy['source_members'], sources, catalog['nodes'], mapping)
        allowed = policy.get('allowed_sources')
        if allowed is not None:
            known = {s['name'] for s in sources.values()} | {json.loads(s['spec']).get('family',s['name']) for s in sources.values()}
            if not isinstance(allowed,list) or not allowed or any(not isinstance(s,str) for s in allowed):
                raise ValueError('allowed_sources must be a non-empty list of source families/names')
            if set(allowed)-known:
                raise ValueError(f'Unknown or unindexed sources: {sorted(set(allowed)-known)}')
            sources = {i:s for i,s in sources.items() if s['name'] in allowed or json.loads(s['spec']).get('family',s['name']) in allowed}
        elif source_members is not None:
            sources = {i:s for i,s in sources.items() if s['name'] in source_members}
        cats = {(r['source'],r['cid']):r['name'] for r in db.execute('SELECT * FROM categories')}
        annotations = defaultdict(list)
        for r in db.execute('SELECT * FROM boxes ORDER BY image,rowid'):
            annotations[r['image']].append((r['cid'],tuple(json.loads(r['coords']))))
        records, excluded = [],Counter()
        area_groups = sorted(set(area_classes or policy['groups']))
        area_counts = {name: {'above': 0, 'equal': 0, 'below': 0} for name in area_groups} if min_box_area is not None else {}
        priority = policy.get('source_priority',['ap10k','animals','lila'])
        for image in db.execute('SELECT images.* FROM images JOIN sources ON sources.id=images.source ORDER BY sources.name,images.original_id'):
            if image['source'] not in sources:
                continue
            source = sources[image['source']]
            allowed_concepts = source_members.get(source['name']) if source_members is not None else None
            spec = json.loads(source['spec'])
            scope = spec.get('catalog_scope',source['name'])
            projected,paths,origins = [],set(),set()
            bad = False
            for cid,box in annotations[image['id']]:
                raw = cats[image['source'],cid]
                scoped = catalog.get('source_names',{}).get(scope,{})
                concept = scoped.get(key(raw),key(raw) if key(raw) in catalog['nodes'] else None)
                if concept not in mapping:
                    excluded[f'{source["name"]}/{raw}'] += 1
                    bad = True
                    continue
                if allowed_concepts is not None and concept not in allowed_concepts:
                    excluded[f'source_members/{source["name"]}/{raw}'] += 1
                    bad = True
                    continue
                group,path = mapping[concept]
                paths.add(path); origins.add((source['name'],raw,concept,group))
                projected.append((group,box))
            if bad:  # Keep the established whole-image exclusion rule.
                continue
            if min_box_area is not None:
                largest_areas = {}
                for group, box in projected:
                    if group not in area_counts:
                        continue
                    area = Fraction(box[2]) * Fraction(box[3])
                    largest_areas[group] = max(area, largest_areas.get(group, 0))
                for group, area in largest_areas.items():
                    relation = 'above' if area > min_box_area else 'below' if area < min_box_area else 'equal'
                    area_counts[group][relation] += 1
                above_threshold = (area > min_box_area for area in largest_areas.values())
                passes = any(above_threshold) if area_classes is None else all(above_threshold)
                if not passes:
                    excluded['min_box_area_filter'] += 1
                    continue
            if projected and spec.get('family')=='lila' and not any(
                    float(b[2])*float(b[3])>lila_min_area for _,b in projected):
                excluded['lila_area_filter'] += 1
                continue
            s = json.loads(image['stamp'])
            source_type = spec.get('family',source['name'])
            rank = priority.index(source_type) if source_type in priority else len(priority)
            token = hashlib.sha256(f'{source["name"]}/{image["original_id"]}'.encode()).hexdigest()
            records.append({'index_id':image['id'],'dataset':source['name'],'source_family':source_type,'priority':rank,
                'image':Path(image['path']),'stamp':s,'image_stamp':{'device':s[0],'inode':s[1]},
                'split':'train','relative':image['original_id'],'rows':list(dict.fromkeys(projected)),
                'paths':paths,'origins':origins,'group_keys':[(source['name'],*g) for g in json.loads(image['groups_json'])],
                'train_only':bool(image['train_only']), 'image_rel':Path('images/train')/(token+Path(image['path']).suffix.lower()),
                'label_rel':Path('labels/train')/(token+'.txt')})
        if not records and min_box_area is None:
            raise ValueError('No eligible images; inspect source-name mappings and policy')
        resplit(records,.1,.1,policy.get('seed',42),groups_only=True)
        # Resolve known duplicate files before allocating sampling slots. Conflicting
        # annotations are excluded rather than silently choosing partial labels.
        identities = defaultdict(list)
        for r in records:
            s = r['stamp']
            identities[(s[0],s[1]) if s[1] else str(r['image'])].append(r)
        unique = []
        for group in identities.values():
            if len({tuple(sorted(r['rows'])) for r in group})>1:
                excluded['duplicate_annotation_conflict_images'] += len(group)
                continue
            winner = min(group,key=lambda r:(r['priority'],r['dataset'],r['relative']))
            unique.append(winner)
            excluded['duplicate_images'] += len(group)-1
        errors = [dict(r) for r in db.execute('SELECT sources.name AS source,errors.path,errors.error FROM errors JOIN sources ON sources.id=errors.source')]
        return unique,dict(excluded),errors,sources,area_counts
    finally:
        db.close()


def hierarchy_counts(records):
    counts = Counter()
    for record in records:
        counts.update({path[:length] for path in record['paths'] for length in range(1, len(path)+1)})
    return counts


def choose(records, maximum, negative_fraction, seed, source_first=True, class_limits=None):
    if maximum<1 or not 0<=negative_fraction<1:
        raise ValueError('Invalid image budget/negative fraction')
    rng = random.Random(seed)
    class_limits = class_limits or {}
    record_classes = [{name for name, _ in record['rows']} for record in records]

    def sampling_path(original_path, index):
        path = ((original_path[0],f'@source_{records[index]["priority"]:08d}',*original_path[1:])
                if source_first else original_path)
        if path[0] in class_limits:
            # Composition outranks source and fine-class priority for EVERY capped
            # output class. Multiple boxes/subspecies of one output class are pure.
            composition = '@mixed_0' if len(record_classes[index]) > 1 else '@single_1'
            path = (path[0], composition, *path[1:])
        return path

    children,leaves,available = defaultdict(set),defaultdict(list),Counter()
    for i,r in enumerate(records):
        prefixes = set()
        for original_path in r['paths']:
            prefixes.update(original_path[:n] for n in range(1,len(original_path)+1))
            path = sampling_path(original_path, i)
            leaves[path].append(i)
            for n in range(1,len(path)+1):
                children[path[:n-1]].add(path[:n])
        available.update(prefixes)
    queues = {}
    for path,indices in leaves.items():
        buckets = defaultdict(lambda:defaultdict(list))
        for i in indices:
            buckets[records[i]['priority']][records[i]['component']].append(i)
        groups = []
        for rank in sorted(buckets):
            part = list(buckets[rank].values()); rng.shuffle(part)
            for values in part: rng.shuffle(values)
            groups.append(deque(deque(values) for values in part))
        queues[path] = groups
    selected,counts = set(),Counter()
    rejected, class_counts = set(), Counter()
    active = {p:set(v) for p,v in children.items()}

    def pop(path):
        if path in queues:
            for groups in queues[path]:
                while groups:
                    values = groups.popleft()
                    while values and (values[0] in selected or values[0] in rejected): values.popleft()
                    if values:
                        value = values.popleft()
                        if values: groups.append(values)
                        return value
            return None
        while active.get(path):
            candidates = sorted(active[path])
            if ((len(path)==1 and (path[0] in class_limits or source_first))
                    or (source_first and len(path)==2 and path[0] in class_limits)):
                branch = candidates[0]  # Mixed first, then source priority inside that composition bucket.
            else:
                low = min(counts[p] for p in candidates)
                branch = rng.choice([p for p in candidates if counts[p]==low])
            value = pop(branch)
            if value is not None: return value
            active[path].remove(branch)
        return None

    negatives = [i for i,r in enumerate(records) if not r['rows']]
    rng.shuffle(negatives)
    if source_first:
        negatives.sort(key=lambda i:records[i]['priority'])
    negative_budget = min(len(negatives),int(maximum*negative_fraction))
    while len(selected)<maximum-negative_budget:
        i = pop(())
        if i is None: break
        classes = record_classes[i]
        if any(class_counts[name] >= limit for name, limit in class_limits.items() if name in classes):
            rejected.add(i)
            continue
        selected.add(i)
        class_counts.update(classes)
        paths = [sampling_path(p, i) for p in records[i]['paths']]
        prefixes = {p[:n] for p in paths for n in range(1,len(p)+1)}
        counts.update(prefixes)
    selected.update(negatives[:negative_budget])
    picked = [r for i,r in enumerate(records) if i in selected]
    return picked,available,hierarchy_counts(picked)


def plan(index,catalog,policy,maximum):
    limits = policy.get('class_max_images', {})
    if (not isinstance(limits, dict) or any(not isinstance(name, str) or name not in policy['groups']
            or type(value) is not int or value < 0 for name, value in limits.items())):
        raise ValueError('class_max_images must map known output class names to nonnegative integers')
    strategy = policy.get('sampling_priority','source_first')
    if strategy not in ('source_first','hierarchy_first'):
        raise ValueError('sampling_priority must be source_first or hierarchy_first')
    records,excluded,errors,sources,area_counts = pool(index,catalog,policy)
    if maximum is None:
        strategy = 'all'
        available = hierarchy_counts(records)
        if limits:
            chosen = []
            if records:
                chosen, _, _ = choose(records, len(records), 0, policy.get('seed',42),
                                      policy.get('sampling_priority','source_first')=='source_first', limits)
            chosen_ids = {r['index_id'] for r in chosen}
            chosen = [r for r in records if not r['rows'] or r['index_id'] in chosen_ids]
        else:
            chosen = records
        counts = hierarchy_counts(chosen)
    else:
        chosen,available,counts = choose(records,maximum,policy.get('negative_fraction',.05),policy.get('seed',42),strategy=='source_first', limits)
    details = [{'path':list(p[:-1] if p[-1]=='@self' else p),
                'source_bucket':p[-1]=='@self','available_images':n,'selected_images':counts[p]}
               for p,n in sorted(available.items())]
    for group in policy['groups']:
        if (group,) not in available:
            details.append({'path':[group],'source_bucket':False,'available_images':0,'selected_images':0})
    provenance = defaultdict(lambda:{'available_images':0,'selected_images':0})
    chosen_ids = {r['index_id'] for r in chosen}
    for r in records:
        for source,raw,concept,group in r['origins']:
            row = provenance[group,concept,source,raw]
            row['available_images'] += 1
            row['selected_images'] += r['index_id'] in chosen_ids
    db = connect(index)
    try:
        inventory = [dict(r) for r in db.execute('''WITH n AS (
          SELECT i.source,b.cid,count(DISTINCT i.id) AS images,count(*) AS boxes
          FROM boxes b JOIN images i ON i.id=b.image GROUP BY i.source,b.cid)
          SELECT s.name AS source,c.cid,c.name AS original_name,coalesce(n.images,0) AS images,
            coalesce(n.boxes,0) AS boxes FROM categories c JOIN sources s ON s.id=c.source
            LEFT JOIN n ON n.source=c.source AND n.cid=c.cid ORDER BY s.name,c.cid''')]
    finally:
        db.close()
    return chosen,{'maximum_images':maximum,'selected_images':len(chosen),'hierarchy_sampling':details,
        'class_max_images':limits,
        'class_limit_priority':'mixed_first' if limits else None,
        'requested_groups':list(policy['groups']),
        'allowed_sources':policy.get('allowed_sources'),
        'source_members':policy.get('source_members'),
        'sampling_priority':strategy,
        'unselected_groups':[g for g in policy['groups'] if not counts[(g,)]],
        'raw_category_inventory':inventory,
        'provenance':[dict(group=k[0],concept=k[1],source=k[2],original_name=k[3],**v) for k,v in sorted(provenance.items())],
        'excluded':excluded,'index_errors':errors,'source_priority':policy.get('source_priority',[]),
        'lila_min_area':policy.get('lila_min_area',1/16),
        'min_box_area':policy.get('min_box_area'),
        'min_box_area_classes':policy.get('min_box_area_classes'),
        'box_area_by_class':area_counts,
        'scope':'Counts are image memberships; sums may exceed unique images. No image decoding/content hash.'},sources


def _link_and_check(source, image, operations):
    image.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, image)
    if operations is not None:
        from repair_images import inspect_image
        from repair_operations import journal_for
        result = inspect_image(image, operations=operations)
        if result['status'] in ('repaired', 'deleted'):
            journal_for(operations, image).unlink(missing_ok=True)
        return result
    return None


def _checked_images(chosen, output, repair, workers):
    operations = output/'.repair-recovery' if repair else None
    try:
        if not repair or workers == 1:
            for record in chosen:
                yield record, _link_and_check(record['image'], output/record['image_rel'], operations)
            return

        # Native decoder warning capture redirects process-wide stderr. Isolate workers.
        from repair_images import initialize_worker
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize_worker) as pool:
            pending = deque()
            try:
                for record in chosen:
                    future = pool.submit(_link_and_check, record['image'], output/record['image_rel'], operations)
                    pending.append((record, future))
                    if len(pending) >= 2 * workers:
                        first, job = pending.popleft()
                        yield first, job.result()
                while pending:
                    first, job = pending.popleft()
                    yield first, job.result()
            finally:
                for _, job in pending:
                    job.cancel()
    finally:
        # Workers have exited. Preserve any journal needed to recover an interrupted write.
        if operations is not None and operations.is_dir() and not any(operations.iterdir()):
            operations.rmdir()


def export(index,catalog,policy,maximum,output,start_id=0,*,repair_images=False,repair_workers=1):
    if repair_workers < 1:
        raise ValueError('repair-workers must be positive')
    if repair_images:
        import cv2
        from PIL import Image
    output = Path(output).resolve()
    if start_id<0 or output.exists():
        raise ValueError('Use a new output directory and nonnegative class-id-start')
    chosen,report,sources = plan(index,catalog,policy,maximum)
    if not chosen:
        raise ValueError('No selected images')
    # Verify source annotation freshness once; never re-decode images.
    for source in sources.values():
        spec = json.loads(source['spec'])
        if fingerprint(spec)!=source['fingerprint']:
            raise ValueError(f'Source changed; update index first: {source["name"]}')
    for r in tqdm(chosen,desc='Check selected file stamps',unit='img'):
        current_stamp = stamp(r['image'])
        r['refresh_stamp'] = current_stamp!=r['stamp']
        if r['refresh_stamp'] and (not repair_images or current_stamp[:2]!=r['stamp'][:2]):
            raise ValueError(f'Image replaced or repair disabled; refresh index: {r["image"]}')
        if output==r['image'].parent or output in r['image'].parents or r['image'].is_relative_to(output):
            raise ValueError('Output must not overlap indexed images')
    labels = sorted({n for r in chosen for n,_ in r['rows']})
    if not labels:
        raise ValueError('No positive output classes; cannot export a zero-class training dataset')
    ids = {n:i+start_id for i,n in enumerate(labels)}
    splitting = resplit(chosen,policy.get('val_fraction',.1),policy.get('test_fraction',.1),policy.get('seed',42))
    output.mkdir(parents=True)
    (output/'INCOMPLETE.txt').write_text('Do not train until REPORT.md and data.yaml exist.\n')
    audit_rows = 0
    evidence_db = connect(index)
    try:
        for r in chosen:
            for box in evidence_db.execute('SELECT * FROM boxes WHERE image=?',(r['index_id'],)):
                if not box['evidence']:
                    raise ValueError('Index lacks original box evidence; rebuild with index --refresh')
                evidence = json.loads(box['evidence'])
                if evidence['format']=='coco':
                    x,y,w,h = map(float,evidence['bbox']); W,H = evidence['width'],evidence['height']
                    r.setdefault('annotation_sizes',set()).add((W,H))
                    expected = [(x+w/2)/W,(y+h/2)/H,w/W,h/H]
                else:
                    expected = list(map(float,evidence['row'].split()[1:]))
                if any(abs(a-float(b))>1e-10 for a,b in zip(expected,json.loads(box['coords']),strict=True)):
                    raise ValueError('Original bbox evidence does not match indexed coordinates')
    finally:
        evidence_db.close()
    kept,repair_counts = [],Counter()
    checked = _checked_images(chosen, output, repair_images, min(repair_workers, len(chosen)))
    with closing(checked), tqdm(total=len(chosen),desc='Write / repair / audit' if repair_images else 'Write and audit hardlinks/labels',unit='img') as progress:
        for r, result in checked:
            progress.update()
            image,label = output/r['image_rel'],output/r['label_rel']
            label.parent.mkdir(parents=True,exist_ok=True)
            if repair_images:
                repair_counts[result['status']] += 1
                if result['status']=='deleted':
                    # The output hardlink is gone; never create its YOLO label.
                    continue
                if result['status']!='healthy' and result['status']!='repaired':
                    raise ValueError(f'Image repair failed: {image}: {result.get("reason")}')
                if r['refresh_stamp'] and r.get('annotation_sizes'):
                    with Image.open(image) as decoded:
                        actual_size = decoded.size
                    if r['annotation_sizes']!={actual_size}:
                        image.unlink()
                        repair_counts['dimension_mismatch_excluded'] += 1
                        continue
                if result['status']=='repaired' or r['refresh_stamp']:
                    # In-place repair also changes the source inode and all aliases.
                    # Update indexed stamps so subsequent sampling accepts our own repair.
                    db = connect(index)
                    try:
                        db.execute("UPDATE images SET stamp=? WHERE json_extract(stamp,'$[0]')=? AND json_extract(stamp,'$[1]')=?",
                                   (json.dumps(stamp(r['image'])),r['stamp'][0],r['stamp'][1]))
                        db.commit()
                    finally:
                        db.close()
                    if r['refresh_stamp']:
                        repair_counts['changed_metadata_refreshed'] += 1
            label.write_text(''.join(f'{ids[n]} '+ ' '.join(b)+'\n' for n,b in r['rows']),encoding='utf-8')
            actual = [(int(line.split()[0]),tuple(line.split()[1:])) for line in label.read_text().splitlines()]
            if actual!=[(ids[n],b) for n,b in r['rows']] or not os.path.samefile(image,r['image']):
                raise ValueError('Independent written label/link audit failed')
            audit_rows += len(actual)
            kept.append(r)
    chosen = kept
    if not any(r['rows'] for r in chosen):
        raise ValueError('No positive images remain after repair; output is incomplete')
    # Recount from retained records, not another directory/image scan.
    class_counts = {name:{s:0 for s in ('train','val','test')} for name in ids}
    hierarchy,provenance = Counter(),Counter()
    for r in chosen:
        for name in {name for name,_ in r['rows']}:
            class_counts[name][r['split']] += 1
        hierarchy.update({p[:n] for p in r['paths'] for n in range(1,len(p)+1)})
        provenance.update((group,concept,source,raw) for source,raw,concept,group in r['origins'])
    splitting['class_image_counts'] = class_counts
    splitting['class_image_fractions'] = {n:{s:c/sum(v.values()) if sum(v.values()) else 0 for s,c in v.items()} for n,v in class_counts.items()}
    splitting['missing_classes'] = {s:[n for n,v in class_counts.items() if not v[s]] for s in ('train','val','test')}
    splitting['groups'] = len({r['component'] for r in chosen})
    splitting['class_independent_groups'] = {n:len({r['component'] for r in chosen if any(k==n for k,_ in r['rows'])}) for n in ids}
    for row in report['hierarchy_sampling']:
        p = tuple(row['path']) + (('@self',) if row['source_bucket'] else ())
        row['selected_images'] = hierarchy[p]
    for row in report['provenance']:
        row['selected_images'] = provenance[row['group'],row['concept'],row['source'],row['original_name']]
    report.update(selected_images=len(chosen),image_repair={'enabled':repair_images,'counts':dict(repair_counts)},
                  unselected_groups=[g for g in policy['groups'] if not hierarchy[(g,)]])
    if repair_images:
        report['scope'] = 'Counts are image memberships; sums may exceed unique images. Selected images decoded/repaired inline; no full image-content hash.'
    if repair_counts['deleted']:
        report['excluded']['undecodable_selected_images'] = repair_counts['deleted']
    if repair_counts['dimension_mismatch_excluded']:
        report['excluded']['changed_image_dimension_mismatch'] = repair_counts['dimension_mismatch_excluded']
    with (output/'selection.jsonl').open('w',encoding='utf-8') as stream:
        for r in chosen:
            stream.write(json.dumps({'image':r['image_rel'].as_posix(),'label':r['label_rel'].as_posix(),
                'source':r['dataset'],'source_family':r['source_family'],'original_id':r['relative'],'source_image':str(r['image']),
                'index_image_id':r['index_id'],'component':r['component'],
                'original_classes':sorted(r['origins']),'output_boxes':[(ids[n],b) for n,b in r['rows']]},ensure_ascii=False)+'\n')
    report.update(names=ids,split=splitting,audited_boxes=audit_rows,
        split_image_counts=dict(Counter(r['split'] for r in chosen)),
        negative_images=sum(not r['rows'] for r in chosen),
        original_box_evidence_audited=True,
        index=str(Path(index).resolve()),source_snapshots=[json.loads(s['spec'])|{'fingerprint':s['fingerprint']} for s in sources.values()],
        catalog=catalog,policy=policy)
    report['source_split_stats'] = source_split_stats(
        ({'source':r['dataset'],'source_family':r['source_family'],'image':r['image_rel'].as_posix(),
          'output_boxes':r['rows']} for r in chosen), report['source_snapshots'])
    names = {i:f'reserved_{i}' for i in range(start_id)} | {v:k for k,v in ids.items()}
    config = {'path':str(output),'train':'images/train','val':'images/val','test':'images/test','names':names,'nc':len(names)}
    import yaml
    (output/'data.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    write_preview(report,output/'REPORT.md')
    (output/'INCOMPLETE.txt').unlink()
    return report


def source_split_stats(records,snapshots=()):
    families = {s['name']:s.get('family',s['name']) for s in snapshots}
    stats = {}
    for record in records:
        source = record.get('source_family') or families.get(record['source'],record['source'])
        split = Path(record['image']).parts[1]
        if split not in ('train','val','test'):
            raise ValueError(f'Unknown selection split: {split}')
        rows = stats.setdefault(source,{s:{'images':0,'negative_images':0,'boxes':0} for s in ('train','val','test')})
        rows[split]['images'] += 1
        rows[split]['negative_images'] += not record['output_boxes']
        rows[split]['boxes'] += len(record['output_boxes'])
    return stats


def write_preview(report,path):
    path = Path(path)
    final = 'names' in report
    names = report.get('names',{})
    selected = {r['path'][0]:r['selected_images'] for r in report['hierarchy_sampling']
                if len(r['path'])==1 and not r['source_bucket'] and r['selected_images']}
    preview_title = '# 动物数据集全量合并预览' if report.get('sampling_priority')=='all' else '# 动物数据集抽样预览'
    lines = ['# 动物数据集统计' if final else preview_title, '',
             f'类别数：**{sum(any(v.values()) for v in report["split"]["class_image_counts"].values()) if final else len(selected)}**；图片总数：**{report["selected_images"]:,}** 张。', '']
    if report.get('class_max_images'):
        lines += ['## 指定类别图片上限', '', '按 train/val/test 合计的含该类图片数计；整图选取，不删除同图其他框。', '',
                  '| 类别 | 上限 | 实际选取 |', '| --- | ---: | ---: |']
        for name, limit in sorted(report['class_max_images'].items()):
            actual = sum(report['split']['class_image_counts'].get(name, {}).values()) if final else selected.get(name, 0)
            lines.append(f'| {name} | {limit} | {actual} |')
        lines.append('')
        if report.get('class_limit_priority') == 'mixed_first':
            lines += ['所有设置限额的类别均优先保留混合图，再用纯该类图片补足额度。混合按不同输出类别判断，不按框数或原始细类数判断。', '']
    if (ratio := report.get('min_box_area')) is not None:
        if area_classes := report.get('min_box_area_classes'):
            labels = '、'.join(f'`{name}`' for name in area_classes)
            lines += [f'框面积门槛适用于 {labels}。图中每个受限类别都至少有一个框严格大于 `{ratio}`。', '']
        else:
            lines += [f'每张图至少有一个目标框的面积占比严格大于 `{ratio}`。', '']
    if final:
        totals = report.get('split_image_counts',{})
        lines += ['| 集合 | 图片数 |', '| --- | ---: |']
        for split in ('train','val','test'):
            value = totals.get(split,0) if totals else '未记录，请刷新报告'
            lines.append(f'| {split} | {value} |')
        lines += [f'| **总计** | **{report["selected_images"]}** |', '',
                  f'负样本：{report.get("negative_images", "未记录")} 张（已计入总数）。', '']
        if report.get('source_split_stats'):
            lines += ['## 来源和划分','','| 来源 | 划分 | 图片 | 负样本 | 框 |','| --- | --- | ---: | ---: | ---: |']
            totals = {s:Counter() for s in ('train','val','test')}
            for source,rows in sorted(report['source_split_stats'].items()):
                for split,row in rows.items():
                    totals[split].update(row)
                    lines.append(f'| {source} | {split} | {row["images"]} | {row["negative_images"]} | {row["boxes"]} |')
            for split,row in totals.items():
                lines.append(f'| 合计 | {split} | {row["images"]} | {row["negative_images"]} | {row["boxes"]} |')
        lines += ['',
                  '## 类别统计', '',
                  '| ID | 类别 | train | val | test | 合计 |',
                  '| ---: | --- | ---: | ---: | ---: | ---: |']
        for name,cid in sorted(names.items(),key=lambda item:item[1]):
            counts = report['split']['class_image_counts'].get(name,{})
            values = [counts.get(s,0) for s in ('train','val','test')]
            chinese = report.get('catalog',{}).get('nodes',{}).get(name,{}).get('chinese','')
            if name=='small_mammal': chinese='小型兽类'
            label = f'{chinese}（{name}）' if chinese else name
            lines.append(f'| {cid} | {label} | '+ ' | '.join(map(str,values+[sum(values)]))+' |')
    else:
        lines += ['尚未划分 train/val/test；实际分集数量在生成数据集后统计。','',
                  '| 类别 | 图片数 |','| --- | ---: |']
        lines += [f'| {name} | {count} |' for name,count in sorted(selected.items())]
    if area_counts := report.get('box_area_by_class'):
        lines += ['', '## 各类别的框面积分布', '',
                  f'阈值为 `{ratio}`。每张图按该类别最大的框计一次。这里统计通过来源和类别规则的索引记录，面积筛选、去重和图片修复均在统计之后。', '',
                  '| 类别 | 大于阈值 | 等于阈值 | 小于阈值 |', '| --- | ---: | ---: | ---: |']
        for name, counts in sorted(area_counts.items()):
            lines.append(f'| {name} | {counts["above"]:,} | {counts["equal"]:,} | {counts["below"]:,} |')
    lines += ['', '按图片数统计，同一图片包含多个类别时分别计入各类，因此各类别合计可能超过图片总数。', '',
              '[附录：原始类别、采样与校验明细](REPORT_APPENDIX.md)']
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_appendix(report,path.with_name('REPORT_APPENDIX.md'))


def refresh_report(directory):
    """Regenerate presentation from saved metadata, without touching images."""
    directory = Path(directory)
    report = json.loads((directory/'report.json').read_text(encoding='utf-8'))
    if 'names' in report:
        with (directory/'selection.jsonl').open(encoding='utf-8') as stream:
            report['source_split_stats'] = source_split_stats((json.loads(line) for line in stream),report.get('source_snapshots',[]))
    if 'names' in report and 'split_image_counts' not in report:
        counts,negatives = Counter(),0
        with (directory/'selection.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                split = Path(row['image']).parts[1]
                if split not in ('train','val','test'):
                    raise ValueError(f'Unknown split in selection.jsonl: {split}')
                counts[split] += 1
                negatives += not row['output_boxes']
        if sum(counts.values())!=report['selected_images']:
            raise ValueError('selection.jsonl count does not match report.json')
        report.update(split_image_counts=dict(counts),negative_images=negatives)
    (directory/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    write_preview(report,directory/'REPORT.md')


def write_appendix(report,path):
    strategy = report.get('sampling_priority')
    maximum = report['maximum_images']
    summary = f'实际选择 {report["selected_images"]} 张。'
    if maximum is not None:
        summary = f'实际选择 {report["selected_images"]} 张，上限 {maximum} 张。'
    mode = {
        'all': '全量合并，保留全部符合筛选条件的图片。',
        'source_first': '按最终类别均衡、来源优先、来源内细类均衡。仅低优先来源拥有的细类可能缺少样本。',
    }.get(strategy, '按最终类别、成员和更细类别递归均衡。')
    lines = ['# 通用动物数据集报告','',summary,'',
        f'请求类别数：{len(report["requested_groups"])}；没有抽到样本的类别：{report["unselected_groups"]}。','',
        f'LILA 专用框面积门槛为 {report["lila_min_area"]:.6f}。LILA 正样本至少有一框严格超过该门槛，入选图片保留全部框。','',
        mode+'多类别同图只保存一次，图片计数可重叠。','',
        '| 层级路径 | 原始标签采样桶 | 可用图片 | 选择图片 |','| --- | --- | ---: | ---: |']
    for r in report['hierarchy_sampling']:
        lines.append(f'| {" / ".join(r["path"])} | {r["source_bucket"]} | {r["available_images"]} | {r["selected_images"]} |')
    if 'image_repair' in report:
        lines += ['','## 图片修复','',json.dumps(report['image_repair'],ensure_ascii=False),'',
                  '内联修复的统计汇总在此处。原位修复会同步影响同一文件的硬链接。']
    if 'names' in report:
        lines += ['','## 最终训练类别与划分','', '| ID | 标签 | train 图片 | val 图片 | test 图片 |','| ---: | --- | ---: | ---: | ---: |']
        for name,cid in report['names'].items():
            counts = report['split']['class_image_counts'].get(name,{})
            lines.append(f'| {cid} | {name} | {counts.get("train",0)} | {counts.get("val",0)} | {counts.get("test",0)} |')
        lines += ['',f'审计框数：{report["audited_boxes"]}；原始框证据核对：{report["original_box_evidence_audited"]}；分组跨集合重叠：{report["split"]["group_overlap"]}。']
    lines += ['','## 索引中的全部原始类别','', '以下为有效索引记录的原始类别数量，尚未应用输出方案；问题图片见 index_errors。','',
        '| 来源 | 原始 ID | 原始名称 | 图片数 | 框数 |','| --- | --- | --- | ---: | ---: |']
    for r in report['raw_category_inventory']:
        values = [str(r[k]).replace('|','\\|') for k in ('source','cid','original_name','images','boxes')]
        lines.append('| '+' | '.join(values)+' |')
    lines += ['','## 原始细类与来源','', '| 输出类 | 通用细类 | 来源 | 原始类别 | 可用 | 选取 |','| --- | --- | --- | --- | ---: | ---: |']
    for r in report.get('provenance',[]):
        values = [str(r[k]).replace('|','\\|') for k in ('group','concept','source','original_name','available_images','selected_images')]
        lines.append('| '+' | '.join(values)+' |')
    lines += ['','## 排除与限制','',json.dumps(report['excluded'],ensure_ascii=False),'',
        '索引问题记录数：'+str(len(report['index_errors'])),
        '粗标注不猜测细类；来源优先不是清晰度评分；不保证未知相邻帧或独立复制图片无泄漏。',
        '分组划分为启发式近似比例，缺失集合/类别详见 report.json。']
    Path(path).write_text('\n'.join(lines)+'\n',encoding='utf-8')
