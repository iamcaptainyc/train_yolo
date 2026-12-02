import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image
import yaml

from label_obstacles import fixed_names, generate


def box(cid, coords, conf=.9):
    return SimpleNamespace(cls=SimpleNamespace(item=lambda: cid), conf=SimpleNamespace(item=lambda: conf),
                           xywhn=[SimpleNamespace(tolist=lambda: coords)])


class Model:
    def __init__(self, interrupt_at=None):
        self.names = dict(fixed_names())
        self.names[4], self.names[9] = self.names[9], self.names[4]
        self.calls = 0
        self.interrupt_at = interrupt_at

    def predict(self, source, **kwargs):
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise KeyboardInterrupt
        assert set(kwargs['classes']) == {4, 5, 6, 7, 8, 9}
        return [SimpleNamespace(path=path, boxes=[
            box(9, [.5, .5, .2, .2]),  # model ID 9 -> manhole -> target ID 4
            box(4, [.2, .2, .1, .1]),  # model ID 4 -> pothole -> target ID 9
            box(4, [.2, .2, .1, .1], .8),  # duplicate new prediction
            box(0, [.5, .5, .5, .5]),  # untrained person prediction must be ignored
            box(8, [.4, .4, .1, .1], .1),  # below threshold
        ]) for path in source]


def setup(root):
    source = root/'source'
    for split, count in (('train', 2), ('val', 1)):
        (source/'images'/split).mkdir(parents=True)
        (source/'labels'/split).mkdir(parents=True)
        for i in range(count):
            Image.new('RGB', (80, 60), 'white').save(source/'images'/split/f'{i}.jpg')
            (source/'labels'/split/f'{i}.txt').write_bytes(b'0 0.500 0.5 0.3 0.4\n33 0.2 0.2 0.1 0.1\n4 0.5 0.5 0.2 0.2')
    (source/'data.yaml').write_text(yaml.safe_dump({'path': str(source), 'names': fixed_names(),
                                                  'train': 'images/train', 'val': 'images/val'}))
    weights = root/'local.pt'
    weights.write_bytes(b'local fake checkpoint for pipeline tests')
    return argparse.Namespace(data=source, output=root/'output', weights=weights, conf=.5, iou=.7,
                              duplicate_iou=.5, imgsz=640, batch=1, max_det=300, device='cpu', label_mode='append')


class ObstacleTests(unittest.TestCase):
    def test_explicit_replacement_keeps_only_obstacle_predictions_from_full_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            args.label_mode = 'replace'
            before = (args.data/'labels/train/0.txt').read_bytes()
            report = generate(args, Model())
            for path in (args.output/'labels').rglob('*.txt'):
                rows = path.read_text().splitlines()
                self.assertEqual({int(row.split()[0]) for row in rows}, {4, 9})
                self.assertEqual(len(rows), 2)
            self.assertEqual(report['settings']['label_mode'], 'replace')
            self.assertEqual(report['splits']['train']['added_boxes'], {4:2, 9:2})
            self.assertFalse(any(report['splits']['train']['retained_original_boxes'].values()))
            self.assertEqual(report['splits']['train']['class_images'][0], 0)
            self.assertEqual((args.data/'labels/train/0.txt').read_bytes(), before)
            self.assertEqual(yaml.safe_load((args.output/'data.yaml').read_text())['names'], fixed_names())
            cached = Model()
            generate(args, cached)
            self.assertEqual(cached.calls, 0)
            args.label_mode = 'append'
            with self.assertRaisesRegex(ValueError, 'different settings'):
                generate(args, Model())

    def test_default_preserves_all_original_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            del args.label_mode
            original = (args.data/'labels/train/0.txt').read_bytes()
            report = generate(args, Model())
            self.assertEqual(report['settings']['label_mode'], 'append')
            for label in (args.output/'labels/train').glob('*.txt'):
                self.assertTrue(label.read_bytes().startswith(original+b'\n'))
            self.assertEqual(report['splits']['train']['retained_original_boxes'][0], 2)
            self.assertEqual(report['splits']['train']['added_boxes'], {9:2})

    def test_restore_cli_recovers_people_and_animals_without_weights_or_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            args.label_mode = 'replace'
            generate(args, Model())
            args.weights.unlink()  # Recovery must not require a model or checkpoint.
            originals = {str(p): (p.read_bytes(), p.stat().st_mtime_ns)
                         for p in (args.data/'labels').rglob('*.txt')}
            images = {str(p): p.stat().st_ino for p in (args.output/'images').rglob('*.jpg')}
            script = Path(__file__).resolve().parents[1]/'label_obstacles.py'
            command = [sys.executable, '-X', 'utf8', str(script), '--restore-originals', '--output', str(args.output)]
            for _ in range(2):
                result = subprocess.run(command, capture_output=True, encoding='utf-8')
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads((args.output/'report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['settings']['label_mode'], 'append')
                self.assertEqual(report['attempt'], {'cached_images':3})
                for label in (args.output/'labels').rglob('*.txt'):
                    lines = label.read_text().splitlines()
                    self.assertEqual([int(row.split()[0]) for row in lines], [0, 33, 4, 9])
                    self.assertTrue(label.read_bytes().startswith(next(iter(originals.values()))[0]+b'\n'))
                self.assertEqual(report['splits']['train']['retained_original_boxes']['0'], 2)
                self.assertEqual(report['splits']['train']['added_boxes'], {'9':2})
            self.assertEqual({str(p): p.stat().st_ino for p in (args.output/'images').rglob('*.jpg')}, images)
            for name, expected in originals.items():
                path = Path(name)
                self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), expected)

    def test_restore_rejects_changed_source_before_altering_any_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            args.label_mode = 'replace'
            generate(args, Model())
            old_labels = {str(p): p.read_bytes() for p in (args.output/'labels').rglob('*.txt')}
            old_state = (args.output/'pseudo_state.json').read_bytes()
            source = args.data/'labels/train/1.txt'
            source.write_bytes(source.read_bytes()+b'\n0 0.7 0.7 0.1 0.1\n')
            args.restore_originals = True
            with self.assertRaisesRegex(ValueError, 'cannot safely reuse'):
                generate(args, None)
            self.assertEqual((args.output/'pseudo_state.json').read_bytes(), old_state)
            self.assertEqual({str(p): p.read_bytes() for p in (args.output/'labels').rglob('*.txt')}, old_labels)

    def test_replacement_empty_predictions_does_not_fall_back_to_original_labels(self):
        class Empty(Model):
            def predict(self, source, **kwargs):
                self.calls += 1
                return [SimpleNamespace(path=path, boxes=[]) for path in source]

        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            args.label_mode = 'replace'
            report = generate(args, Empty())
            self.assertTrue(all(path.read_bytes() == b'' for path in (args.output/'labels').rglob('*.txt')))
            self.assertEqual(report['splits']['train']['negative_images'], 2)
            self.assertEqual(report['splits']['val']['negative_images'], 1)

    def test_failed_batch_falls_back_to_individual_images_and_retries_only_failures(self):
        class Failing(Model):
            def predict(self, source, **kwargs):
                if any(Path(path).name == '1.jpg' for path in source):
                    raise RuntimeError('simulated decode failure')
                return super().predict(source, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            args.batch = 2
            report = generate(args, Failing())
            self.assertEqual(report['splits']['train']['images'], 1)
            self.assertEqual(report['splits']['val']['images'], 1)
            self.assertEqual(len(report['issues']), 1)
            self.assertTrue(report['issues'][0]['image'].endswith('1.jpg'))
            recovered = Model()
            report = generate(args, recovered)
            self.assertEqual(recovered.calls, 1)
            self.assertEqual(report['splits']['train']['images'], 2)
            self.assertEqual(report['issues'], [])

    def test_prediction_image_mismatch_stops_without_certifying_output(self):
        class WrongImage(Model):
            def predict(self, source, **kwargs):
                results = super().predict(source, **kwargs)
                results[0].path = 'wrong.jpg'
                return results

        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            with self.assertRaisesRegex(ValueError, 'Prediction/image mismatch'):
                generate(args, WrongImage())
            self.assertTrue((args.output/'INCOMPLETE.txt').is_file())
            self.assertFalse((args.output/'data.yaml').exists())

    def test_adds_only_six_classes_preserves_originals_and_maps_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            before = (args.data/'labels/train/0.txt').read_bytes()
            report = generate(args, Model())
            self.assertEqual(report['splits']['train']['images'], 2)
            self.assertEqual(report['splits']['train']['added_boxes'], {9:2})
            self.assertEqual(report['splits']['train']['duplicates_skipped'], 4)
            self.assertEqual(report['splits']['train']['new_obstacle_images'], 0)
            self.assertEqual((args.data/'labels/train/0.txt').read_bytes(), before)
            for path in (args.output/'labels/train').glob('*.txt'):
                content = path.read_bytes()
                self.assertTrue(content.startswith(before+b'\n'))
                self.assertEqual(content.splitlines()[-1], b'9 0.2 0.2 0.1 0.1')
            for image in (args.output/'images/train').glob('*.jpg'):
                self.assertTrue(any(os.path.samefile(image, source) for source in (args.data/'images/train').glob('*.jpg')))
            config = yaml.safe_load((args.output/'data.yaml').read_text())
            self.assertEqual(config['names'], fixed_names())
            self.assertEqual(config['train'], 'train.txt')
            self.assertEqual(config['nc'], 46)
            self.assertFalse((args.output/'INCOMPLETE.txt').exists())
            self.assertIn('新增伪框', (args.output/'REPORT.md').read_text(encoding='utf-8'))
            cached = Model()
            rerun = generate(args, cached)
            self.assertEqual(cached.calls, 0)
            self.assertEqual(rerun['attempt']['cached_images'], 3)
            self.assertEqual(rerun['splits'], report['splits'])

    def test_interrupt_resume_and_changed_source_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            with self.assertRaises(KeyboardInterrupt):
                generate(args, Model(interrupt_at=2))
            self.assertTrue((args.output/'INCOMPLETE.txt').exists())
            resumed = Model()
            report = generate(args, resumed)
            self.assertEqual(resumed.calls, 2)
            self.assertEqual(report['attempt']['cached_images'], 1)
            label = args.data/'labels/train/0.txt'
            label.write_bytes(label.read_bytes()+b'\n9 0.2 0.2 0.1 0.1\n')
            changed = Model()
            report = generate(args, changed)
            self.assertEqual(changed.calls, 1)
            self.assertEqual(report['splits']['train']['added_boxes'], {9:1})

    def test_rejects_changed_settings_or_wrong_names_before_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = setup(Path(tmp))
            generate(args, Model())
            original = (args.output/'data.yaml').read_bytes()
            args.conf = .6
            with self.assertRaisesRegex(ValueError, 'different settings'):
                generate(args, Model())
            self.assertEqual((args.output/'data.yaml').read_bytes(), original)
            config = yaml.safe_load((args.data/'data.yaml').read_text())
            config['names'][4] = 'wrong_name'
            (args.data/'data.yaml').write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, 'exactly match'):
                generate(args, Model())


if __name__ == '__main__':
    unittest.main()
