import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import yaml

from label_people import generate, main, report_only
from label_obstacles import fixed_names


def box(cid, coords, conf=.9):
    return SimpleNamespace(cls=SimpleNamespace(item=lambda:cid),conf=SimpleNamespace(item=lambda:conf),
                           xywhn=[SimpleNamespace(tolist=lambda:coords)])


class Model:
    names = {5:'person', 9:'cat'}
    def __init__(self):
        self.seen = 0
    def predict(self,source,**kwargs):
        self.seen += len(source)
        assert kwargs['classes'] == [5]
        return [SimpleNamespace(path=path,boxes=[box(5,[.2,.2,.1,.1]),box(5,[.7,.7,.2,.2]),
                    box(5,[.7,.7,.2,.2],.8),box(9,[.4,.4,.2,.2])]) for path in source]


def setup(root):
    source = root/'source'
    for split,count in [('train',2),('val',1)]:
        for i in range(count):
            image = source/'images'/split/f'{i}.jpg'
            label = source/'labels'/split/f'{i}.txt'
            image.parent.mkdir(parents=True,exist_ok=True)
            label.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(400,300),'white').save(image)
            label.write_bytes(b'29 0.500 0.5 0.3 0.4\n33 0.4 0.4 0.1 0.1\n0 0.2 0.2 0.1 0.1'
                              if split == 'train' and i == 0 else b'29 0.5 0.5 0.3 0.4\n')
    (source/'data.yaml').write_text(yaml.safe_dump({'names':fixed_names(),
                                                   'train':'images/train','val':'images/val'}))
    weights = root/'local.pt'
    weights.write_bytes(b'synthetic weights for tests, not loaded')
    return argparse.Namespace(data=source,weights=weights,output=root/'output',person_id=None,
        conf=.5,iou=.7,duplicate_iou=.5,imgsz=640,batch=2,device='cpu',max_det=300,preview_size=960)


class PersonTests(unittest.TestCase):
    def test_no_person_predictions_keep_original_labels_and_create_no_review_images(self):
        class Empty(Model):
            def predict(self,source,**kwargs):
                return [SimpleNamespace(path=path,boxes=[]) for path in source]
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            original = {p.read_bytes() for p in (args.data/'labels').rglob('*.txt')}
            report = generate(args,Empty())
            self.assertTrue(report['completed'])
            self.assertEqual(report['total']['added_person_boxes'],0)
            self.assertEqual(report['total']['preview_images'],0)
            self.assertEqual(list((args.output/'preview/person').glob('*.jpg')),[])
            self.assertTrue(all(p.read_bytes() in original for p in (args.output/'labels').rglob('*.txt')))

    def test_person_only_additions_preserve_all_originals_and_generate_review_and_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            originals = {str(p):p.read_bytes() for p in (args.data/'labels').rglob('*.txt')}
            from visualize_yolo import render_image
            with patch('label_people.render_image',wraps=render_image) as render:
                report = generate(args,Model())
            self.assertTrue(report['completed'])
            self.assertEqual(report['total']['added_person_boxes'],5)
            self.assertEqual(report['total']['images_with_added_people'],3)
            self.assertEqual(report['total']['original_boxes'],5)
            self.assertEqual(report['total']['duplicates_skipped'],4)
            self.assertEqual(report['total']['preview_images'],3)
            self.assertEqual(report['summary'],dict(class_count=46,present_class_count=3,
                images=3,negative_images=0,boxes=10))
            classes = {row['name']:row for row in report['classes']}
            self.assertEqual((classes['person']['images'],classes['person']['boxes']),(3,6))
            self.assertEqual(classes['person']['splits']['train'],dict(images=2,boxes=4))
            self.assertEqual((classes['cat']['images'],classes['cat']['boxes']),(3,3))
            self.assertEqual((classes['dog']['images'],classes['dog']['boxes']),(1,1))
            self.assertEqual(classes['wolf']['boxes'],0)
            self.assertEqual(report['splits']['train']['boxes'],7)
            self.assertEqual(report['splits']['val']['boxes'],3)
            self.assertEqual(render.call_count,3)
            self.assertEqual({row[0] for row in render.call_args_list[0].args[1]},{0,29,33})
            self.assertEqual(len(list((args.output/'preview/person').glob('*.jpg'))),3)
            for p in (args.output/'labels').rglob('*.txt'):
                self.assertTrue(any(p.read_bytes().startswith(raw) for raw in originals.values()))
                self.assertTrue(all(int(row.split()[0]) in (0,29,33) for row in p.read_text().splitlines()))
            config = yaml.safe_load((args.output/'data.yaml').read_text())
            self.assertEqual(config['names'],fixed_names())
            self.assertEqual(config['nc'],46)
            for name, raw in originals.items(): self.assertEqual(Path(name).read_bytes(),raw)
            for image in (args.output/'images').rglob('*.jpg'):
                self.assertTrue(any(os.path.samefile(image,src) for src in (args.data/'images').rglob('*.jpg')))
            with (args.output/'added_people.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows),5)
            self.assertEqual({row['person_id'] for row in rows},{'0'})
            self.assertTrue(all(Path(row['preview']).is_file() for row in rows))
            self.assertFalse((args.output/'INCOMPLETE.txt').exists())
            cached = Model()
            repeated = generate(args,cached)
            self.assertEqual(cached.seen,0)
            self.assertEqual(repeated['total'],report['total'])
            self.assertEqual(repeated['classes'],report['classes'])

    def test_report_only_updates_legacy_report_without_weights_inference_or_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            expected = generate(args,Model())
            legacy = json.loads((args.output/'report.json').read_text(encoding='utf-8'))
            del legacy['classes'], legacy['summary']
            for row in [legacy['total'], *legacy['splits'].values()]:
                row.pop('boxes')
                row.pop('negative_images')
            (args.output/'report.json').write_text(json.dumps(legacy),encoding='utf-8')
            (args.output/'REPORT.md').write_text('old people-only report',encoding='utf-8')
            args.weights.unlink()
            # Every image, label, manifest, YAML, preview and prediction cache must stay intact.
            before = {p:(p.read_bytes(),p.stat().st_mtime_ns) for p in args.output.rglob('*')
                      if p.is_file() and p.name not in ('report.json','REPORT.md')}
            with patch.dict('sys.modules',{'ultralytics':None}), \
                 patch('sys.argv',['label_people.py','--report-only','--output',str(args.output)]), \
                 patch('label_people.render_image',side_effect=AssertionError('must not render images')), \
                 patch.object(Model,'predict',side_effect=AssertionError('must not infer')):
                main()
            actual = json.loads((args.output/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(actual['summary'],expected['summary'])
            self.assertEqual(actual['classes'],expected['classes'])
            self.assertEqual(actual['total'],expected['total'])
            self.assertEqual(actual['attempt'],legacy['attempt'])
            after = {p:(p.read_bytes(),p.stat().st_mtime_ns) for p in args.output.rglob('*')
                     if p.is_file() and p.name not in ('report.json','REPORT.md')}
            self.assertEqual(before,after)
            text = (args.output/'REPORT.md').read_text(encoding='utf-8')
            self.assertIn('完整类别统计',text)
            self.assertIn('| 29 | cat |',text)
            self.assertIn('| 45 | wolf |',text)

    def test_report_only_counts_negative_images_and_multiple_boxes_across_all_splits(self):
        class Empty(Model):
            def predict(self,source,**kwargs):
                return [SimpleNamespace(path=path,boxes=[]) for path in source]
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            (args.data/'labels/train/1.txt').write_bytes(b'')
            image = args.data/'images/test/extra.jpg'
            image.parent.mkdir(parents=True)
            Image.new('RGB',(100,100)).save(image)
            label = args.data/'labels/test/extra.txt'
            label.parent.mkdir(parents=True)
            label.write_text('30 0.2 0.2 0.1 0.1\n30 0.7 0.7 0.2 0.2\n')
            config = yaml.safe_load((args.data/'data.yaml').read_text())
            config['test'] = 'images/test'
            (args.data/'data.yaml').write_text(yaml.safe_dump(config))
            expected = generate(args,Empty())
            (args.output/'report.json').unlink()  # Counting also works without inference history.
            actual = report_only(args.output)
            self.assertEqual(actual['summary'],dict(class_count=46,present_class_count=4,
                images=4,negative_images=1,boxes=6))
            self.assertEqual(actual['splits']['train']['negative_images'],1)
            self.assertEqual(actual['splits']['test']['boxes'],2)
            cattle = next(row for row in actual['classes'] if row['name'] == 'cattle')
            self.assertEqual(cattle['splits']['test'],dict(images=1,boxes=2))
            self.assertEqual(actual['classes'],expected['classes'])

    def test_person_id_collision_is_checked_before_any_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = setup(root)
            config = yaml.safe_load((args.data/'data.yaml').read_text())
            config['names'][0] = 'bear'
            (args.data/'data.yaml').write_text(yaml.safe_dump(config))
            args.person_id = 0
            with self.assertRaisesRegex(ValueError,'already used'):
                generate(args,Model())
            self.assertFalse(args.output.exists())
            args.person_id = None
            with self.assertRaisesRegex(ValueError,'already used'):
                generate(args,Model())
            self.assertFalse(args.output.exists())
            # Unused definitions can be replaced regardless of placeholder spelling.
            for cid in range(27):
                config['names'][cid] = f'not_a_reserved_name_{cid}'
            original_yaml = yaml.safe_dump(config)
            (args.data/'data.yaml').write_text(original_yaml)
            label = args.data/'labels/train/0.txt'
            label.write_bytes(b'29 0.500 0.5 0.3 0.4\n33 0.4 0.4 0.1 0.1\n')
            report = generate(args,Model())
            self.assertEqual(report['settings']['person_id'],0)
            actual = yaml.safe_load((args.output/'data.yaml').read_text())
            self.assertEqual(actual['names'],fixed_names())
            self.assertEqual(actual['nc'],46)
            self.assertEqual((args.data/'data.yaml').read_text(),original_yaml)

    def test_other_used_id_conflicts_are_not_silently_renamed(self):
        for cid, name in [(29,'dog'), (46,'cat')]:
            with self.subTest(cid=cid), tempfile.TemporaryDirectory() as tmp:
                args = setup(Path(tmp))
                config = yaml.safe_load((args.data/'data.yaml').read_text())
                config['names'][cid] = name
                (args.data/'data.yaml').write_text(yaml.safe_dump(config))
                (args.data/'labels/train/0.txt').write_text(f'{cid} 0.5 0.5 0.2 0.2\n')
                model = Model()
                with self.assertRaisesRegex(ValueError,'already used'):
                    generate(args,model)
                self.assertEqual(model.seen,0)
                self.assertFalse(args.output.exists())

    def test_nonzero_person_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            args.person_id = 46
            with self.assertRaisesRegex(ValueError,'requires person ID 0'):
                generate(args,Model())
            self.assertFalse(args.output.exists())

    def test_failed_preview_is_reported_then_retried_from_cached_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            with patch('label_people.render_image',side_effect=OSError('simulated preview failure')):
                report = generate(args,Model())
            self.assertFalse(report['completed'])
            self.assertEqual(report['total']['added_person_boxes'],5)
            self.assertTrue((args.output/'REPORT.md').is_file())
            self.assertTrue((args.output/'INCOMPLETE.txt').is_file())
            cached = Model()
            report = generate(args,cached)
            self.assertEqual(cached.seen,0)
            self.assertTrue(report['completed'])
            self.assertEqual(report['total']['preview_images'],3)

    def test_inference_failure_keeps_original_image_and_boxes_and_retries_it(self):
        class Failing(Model):
            def predict(self,source,**kwargs):
                if any(Path(path).name == '1.jpg' for path in source):
                    raise RuntimeError('simulated inference failure')
                return super().predict(source,**kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            report = generate(args,Failing())
            self.assertFalse(report['completed'])
            self.assertEqual(report['total']['images'],3)
            self.assertEqual(len(report['issues']),1)
            self.assertEqual(len(list((args.output/'images').rglob('*.jpg'))),3)
            cached = Model()
            report = generate(args,cached)
            self.assertEqual(cached.seen,1)
            self.assertTrue(report['completed'])


if __name__ == '__main__':
    unittest.main()
