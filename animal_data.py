"""Generic animal inventory, configurable preview and hierarchical YOLO sampling."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

from filelock import FileLock
import yaml

from animal_index import build
from animal_sampling import export, plan, write_preview, refresh_report

ROOT = Path(__file__).parent


def parse_area_ratio(value):
    try:
        ratio = Fraction(value)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise argparse.ArgumentTypeError('Use a decimal or fraction, e.g. 0.0625 or 1/16') from exc
    if not 0 <= ratio < 1:
        raise argparse.ArgumentTypeError('Box area ratio must be >= 0 and < 1')
    return ratio


def area_ratio(value):
    return float(parse_area_ratio(value))


def parse_class_limits(specs):
    limits = {}
    for spec in specs:
        name, separator, value = spec.partition('=')
        if not separator or not name or not value.isdecimal() or name in limits:
            raise ValueError(f'Invalid/duplicate --class-max-images {spec!r}; use dog=5000')
        limits[name] = int(value)
    return limits


def read(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))


def specs_from_args(args):
    specs = []
    if args.sources:
        manifest = read(args.sources)
        base = args.sources.resolve().parent
        for entry in manifest['sources']:
            spec = dict(entry)
            for field in ('yaml','images'):
                if field in spec:
                    p = Path(spec[field]).expanduser()
                    spec[field] = str((base/p).resolve() if not p.is_absolute() else p.resolve())
            if 'annotations' in spec:
                spec['annotations'] = [str((base/Path(p)).resolve()) if not Path(p).is_absolute() else str(Path(p).resolve()) for p in spec['annotations']]
            specs.append(spec)
    if args.ap10k:
        candidates = [p for p in (args.ap10k,args.ap10k/'ap-10k',args.ap10k/'ap10k') if (p/'annotations').is_dir() and (p/'data').is_dir()]
        if len(candidates)!=1:
            raise ValueError('Expected one AP-10K root containing annotations/ and data/')
        root = candidates[0].resolve()
        specs.append({'name':'ap10k','family':'ap10k','kind':'coco','catalog_scope':'ap10k','images':str(root/'data'),
            'annotations':[str(root/'annotations'/f'ap10k-{s}-split{args.ap10k_split}.json') for s in ('train','val','test')]})
    if args.animals:
        path = args.animals.resolve()
        specs.append({'name':'animals','family':'animals','kind':'yolo','yaml':str(path/'data.yaml' if path.is_dir() else path)})
    if args.lila_source:
        matches = sorted(args.lila_source.resolve().glob('*/selection/selected_annotations.json'))
        if not matches:
            raise ValueError('No LILA */selection/selected_annotations.json found')
        for path in matches:
            root = path.parent.parent
            specs.append({'name':root.name,'catalog_scope':root.name,'family':'lila','kind':'coco',
                'images':str(root/'images'),'annotations':[str(path)],'require_groups':True})
    if not specs:
        raise ValueError('Provide --sources and/or --ap10k/--animals/--lila-source')
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    report = sub.add_parser('report',help='Refresh reports only; no image scan or sampling')
    report.add_argument('--dataset',type=Path,required=True)
    index = sub.add_parser('index',help='Build/update raw-source SQLite inventory')
    index.add_argument('--index',type=Path,required=True)
    index.add_argument('--sources',type=Path,help='Generic source manifest YAML')
    index.add_argument('--ap10k',type=Path)
    index.add_argument('--ap10k-split',type=int,choices=[1,2,3],default=1)
    index.add_argument('--animals',type=Path)
    index.add_argument('--lila-source',type=Path)
    index.add_argument('--refresh',action='store_true',help='Rebuild even unchanged source metadata; use after image changes')
    for command in ('preview','sample'):
        parser = sub.add_parser(command)
        parser.add_argument('--index',type=Path,required=True)
        parser.add_argument('--catalog',type=Path,default=ROOT/'configs/animal_catalog.json')
        parser.add_argument('--policy',type=Path,default=ROOT/'configs/camping19.yaml')
        parser.add_argument('--source-config',type=Path,help='Source selection YAML with allowed_sources and/or source_members')
        parser.add_argument('--only-sources',nargs='+',help='Allowed source families or exact source names; overrides source config/policy')
        budget = parser.add_mutually_exclusive_group()
        budget.add_argument('--max-images',type=int,
                            help='Limit and sample images (default: no limit)')
        budget.add_argument('--all-images',dest='max_images',action='store_const',const=None,
                            help='Explicitly use the default of all eligible images')
        parser.add_argument('--class-max-images', action='extend', nargs='+', metavar='CLASS=N',
                            help='Hard per-class image limits, e.g. dog=5000; prefer mixed-class images before pure images for every capped class; 0 excludes the class')
        parser.add_argument('--source-first',action=argparse.BooleanOptionalAction,default=None,
                            help='With --max-images, prioritize sources within each class or use --no-source-first for fine-class balance')
        parser.add_argument('--lila-min-area', '--lila-ratio', '--lila_ratio',
                            dest='lila_min_area', type=area_ratio, default=None,
                            help='LILA bbox/image area threshold, e.g. 1/16; overrides policy, not a source quota')
        parser.add_argument('--min-box-area',type=parse_area_ratio,
                            help='Keep images with any target box strictly above this area ratio across all sources')
        parser.add_argument('--min-box-area-classes',nargs='+',metavar='CLASS',
                            help='Apply --min-box-area only to the named output classes present in each image')
        parser.add_argument('--output',type=Path,required=True,help='New output directory (preview: reports only)')
        if command=='sample':
            parser.add_argument('--class-id-start',type=int,default=0)
            parser.add_argument('--repair-workers',type=int,default=8,
                                help='Parallel image inspection processes during sampling (default: 8)')
            parser.add_argument('--repair-images',action=argparse.BooleanOptionalAction,default=True,
                                help='Check/repair each selected image while writing (default: enabled)')
    args = p.parse_args()
    try:
        if args.command=='report':
            refresh_report(args.dataset)
            print(args.dataset/'REPORT.md')
            return
        if args.command=='index':
            args.index.parent.mkdir(parents=True,exist_ok=True)
            with FileLock(str(args.index)+'.lock',timeout=0):
                print(json.dumps(build(args.index,specs_from_args(args),args.refresh),ensure_ascii=False,indent=2))
            return
        if not args.index.is_file():
            raise ValueError('Index does not exist; run index first')
        if args.output.exists() or (args.max_images is not None and args.max_images<1):
            raise ValueError('Use a new output directory and positive max-images')
        catalog,policy = read(args.catalog),read(args.policy)
        if args.source_config:
            source_config = read(args.source_config)
            if not isinstance(source_config,dict) or not source_config or source_config.keys()-{'allowed_sources','source_members'}:
                raise ValueError('Source config must contain allowed_sources and/or source_members')
            policy.update(source_config)
        if args.only_sources is not None:
            policy['allowed_sources'] = args.only_sources
        if args.class_max_images is not None:
            policy['class_max_images'] = {**policy.get('class_max_images', {}),
                                         **parse_class_limits(args.class_max_images)}
        if args.source_first is not None:
            policy['sampling_priority'] = 'source_first' if args.source_first else 'hierarchy_first'
        if args.min_box_area_classes is not None:
            policy['min_box_area_classes'] = args.min_box_area_classes
        if args.min_box_area is not None:
            policy['min_box_area'] = str(args.min_box_area)
            if policy.get('min_box_area_classes') is None:
                policy['lila_min_area'] = 0
        if args.lila_min_area is not None:
            policy['lila_min_area'] = args.lila_min_area
        v,t = policy.get('val_fraction',.1),policy.get('test_fraction',.1)
        if not (0<=v<1 and 0<=t<1 and v+t<1):
            raise ValueError('Invalid val/test fractions')
        with FileLock(str(args.index)+'.lock',timeout=0):
            if args.command=='sample':
                report = export(args.index,catalog,policy,args.max_images,args.output,args.class_id_start,
                                repair_images=args.repair_images,repair_workers=args.repair_workers)
            else:
                _,report,_ = plan(args.index,catalog,policy,args.max_images)
                args.output.mkdir(parents=True)
                write_preview(report,args.output/'REPORT.md')
                (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'{args.command}: {report["selected_images"]} images; {args.output/"REPORT.md"}')
    except KeyboardInterrupt:
        p.exit(130,'\nInterrupted. Committed index sources remain valid; rerun index. Use new output for sample retry.\n')
    except (ValueError,OSError,KeyError,TypeError,yaml.YAMLError) as exc:
        p.exit(1,f'Error: {exc}\n')


if __name__=='__main__':
    main()
