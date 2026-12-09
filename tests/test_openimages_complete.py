import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml
from PIL import Image

from openimages_complete import complete_local_annotations, mapper, LocalCarPredictor, CarModelError

ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    cache, source = root/'cache', root/'existing'
    meta = cache/'_metadata'
    meta.mkdir(parents=True)
    names = ['Cat','Dog','Person','Man','Car','Pig','Human face','Elephant','Bird','Eagle']
    (meta/'boxable_classes.csv').write_text(''.join(f'/m/{i},{name}\n' for i,name in enumerate(names)))
    image_paths = []
    for output_split, official_split, image_id, labels in (
            ('train','train',1,'0 0.3 0.4 0.4 0.4\n'),
            ('val','validation',2,'1 0.3 0.4 0.4 0.4\n'),
            ('val','train',3,'')):
        filename = f'{official_split}_{image_id:016x}.jpg'
        image = source/'images'/output_split/filename
        label = source/'labels'/output_split/Path(filename).with_suffix('.txt')
        image.parent.mkdir(parents=True,exist_ok=True)
        label.parent.mkdir(parents=True,exist_ok=True)
        image.write_bytes(f'local existing image {image_id}'.encode())
        label.write_text(labels)
        image_paths.append(image)
    (source/'data.yaml').write_text(yaml.safe_dump({'names':['cat','pig'],
                                                  'train':'images/train','val':'images/val'}))
    header = 'ImageID,LabelName,XMin,YMin,XMax,YMax,IsGroupOf,IsDepiction\n'
    rows = ''.join(f'{1:016x},/m/{cid},0.1,0.2,0.5,0.6,0,0\n' for cid in (0,1,2,3,4,5,6,8,9))
    rows += f'{1:016x},/m/1,0.1,0.2,0.5,0.6,1,0\n'
    rows += f'{1:016x},/m/1,0.1,0.2,0.5,0.6,0,1\n'
    rows += f'{3:016x},/m/4,0.1,0.2,0.5,0.6,0,0\n'
    rows += f'{99:016x},/m/1,0.1,0.2,0.5,0.6,0,0\n'
    (meta/'train_boxes.csv').write_text(header+rows)
    (meta/'validation_boxes.csv').write_text(header+f'{2:016x},/m/7,0.1,0.2,0.5,0.6,0,0\n')
    return SimpleNamespace(output=cache, images_from=source, yolo_output=root/'complete',
                           mapping_config=ROOT/'configs/openimages_sentry46.yaml', classes=None), image_paths


class CompletionTests(unittest.TestCase):
    def test_wrong_local_model_stops_without_publishing_partial_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, images = fixture(Path(tmp))
            for image in (images[0], images[2]):
                Image.new('RGB',(100,80),'white').save(image)
            weights = Path(tmp)/'wrong.pth'
            weights.write_bytes(b'local invalid model fixture')
            pose = LocalCarPredictor(weights,'cpu',32)
            with patch('vehicle_pose.CFVPredictor', side_effect=ValueError('Wrong checkpoint')):
                with self.assertRaisesRegex(CarModelError,'Could not load'):
                    complete_local_annotations(args,pose)
            self.assertFalse(args.yolo_output.exists())

    def test_car_pose_preserves_official_boxes_and_all_other_labels_and_reuses_cache(self):
        class Pose:
            digest = 'local-car-pose-model'
            def __init__(self, angles):
                self.angles, self.seen = list(angles), 0
            def predict(self, crops):
                self.seen += len(crops)
                result, self.angles = self.angles[:len(crops)], self.angles[len(crops):]
                return result

        with tempfile.TemporaryDirectory() as tmp:
            args, images = fixture(Path(tmp))
            for image in (images[0], images[2]):
                Image.new('RGB',(100,80),'white').save(image)
            csv_path = args.output/'_metadata/train_boxes.csv'
            with csv_path.open('a') as stream:
                stream.write(f'{1:016x},/m/4,0.6,0.1,0.9,0.5,0,0\n')
                stream.write(f'{1:016x},/m/4,0.1,0.2,0.5,0.6,0,0\n')  # duplicate official Car
            args.car_batch = 2
            pose = Pose([0,90,180])
            with patch('download_openimages.download', side_effect=AssertionError('No downloads')):
                report = complete_local_annotations(args, pose)
            self.assertEqual(pose.seen,3)
            counts = report['car_orientation']['counts']
            self.assertEqual({name:counts[name] for name in ('car_head','car_side','car_tail')},
                             {'car_head':1,'car_side':1,'car_tail':1})
            label = args.yolo_output/'labels/train'/images[0].with_suffix('.txt').name
            rows = [row.split() for row in label.read_text().splitlines()]
            self.assertEqual({int(row[0]) for row in rows},{0,1,3,29,33,34})
            self.assertIn(['1','0.3','0.4','0.4','0.4'],rows)
            self.assertIn(['3','0.75','0.3','0.3','0.4'],rows)
            tail = args.yolo_output/'labels/val'/images[2].with_suffix('.txt').name
            self.assertEqual(tail.read_text().split(),['2','0.3','0.4','0.4','0.4'])
            with (args.yolo_output/'unmapped_boxes.csv').open(newline='') as stream:
                self.assertNotIn('Car',{row['official_class'] for row in csv.DictReader(stream)})
            with (args.yolo_output/'car_angles.csv').open(newline='') as stream:
                audit = list(csv.DictReader(stream))
            self.assertEqual([row['target_id'] for row in audit],['1','3','2'])
            self.assertTrue((args.output/'_metadata/openimages_car_angles.sqlite').is_file())
            args.yolo_output = Path(tmp)/'cached_export'
            cached = Pose([])
            second = complete_local_annotations(args,cached)
            self.assertEqual(cached.seen,0)
            self.assertEqual(second['car_orientation']['counts']['cached_boxes'],3)
            self.assertEqual(second['after_boxes_by_class'],report['after_boxes_by_class'])
            args.yolo_output = Path(tmp)/'new_model'
            different = Pose([90,90,90])
            different.digest = 'another-model'
            third = complete_local_annotations(args,different)
            self.assertEqual(different.seen,3)
            self.assertEqual(third['car_orientation']['counts']['car_side'],3)

    def test_failed_car_pose_records_unmapped_but_keeps_other_official_annotations(self):
        class InvalidPose:
            digest = 'invalid-test-model'
            def predict(self,crops):
                return [float('nan')]*len(crops)
        with tempfile.TemporaryDirectory() as tmp:
            args, images = fixture(Path(tmp))
            for image in (images[0],images[2]):
                Image.new('RGB',(100,80),'white').save(image)
            report = complete_local_annotations(args,InvalidPose())
            self.assertEqual(report['car_orientation']['counts']['failed_boxes'],2)
            self.assertEqual(report['after_boxes_by_class']['train']['dog'],1)
            self.assertEqual(report['after_boxes_by_class']['train']['person'],1)
            self.assertEqual(report['images_by_split'],{'train':1,'val':2})
            failed = [row for row in report['unmapped_classes'] if row['class']=='Car']
            self.assertEqual(failed,[{'class':'Car','reason':'car_pose_failed','boxes':2}])
            self.assertEqual(len(report['car_orientation']['issues']),2)

    def test_image_missing_from_local_official_csv_is_explicitly_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, images = fixture(Path(tmp))
            path = args.output/'_metadata/train_boxes.csv'
            path.write_text(''.join(line for line in path.read_text().splitlines(keepends=True)
                                    if not line.startswith(f'{3:016x},')))
            report = complete_local_annotations(args)
            self.assertEqual(report['images_by_split'], {'train':1,'val':2})
            self.assertEqual(report['images_without_official_rows'],
                             [{'official_split':'train','image_id':f'{3:016x}','source_image':str(images[2])}])
            self.assertTrue((args.yolo_output/'images/val'/images[2].name).is_file())

    def test_complete_all_existing_image_boxes_and_record_unmapped_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, images = fixture(Path(tmp))
            original = {str(path):path.read_bytes() for path in args.images_from.rglob('*') if path.is_file()}
            with patch('download_openimages.download', side_effect=AssertionError('No downloads allowed')), \
                    patch('urllib.request.urlopen', side_effect=AssertionError('No network allowed')):
                report = complete_local_annotations(args)
            config = yaml.safe_load((args.yolo_output/'data.yaml').read_text())
            self.assertEqual(config['nc'],46)
            self.assertEqual(config['names'][0],'person')
            self.assertEqual(config['names'][33],'dog')
            label = args.yolo_output/'labels/train'/images[0].with_suffix('.txt').name
            rows = label.read_text().splitlines()
            self.assertEqual({int(line.split()[0]) for line in rows}, {0,29,33,34})
            self.assertEqual(len(rows),4)  # Person/Man coalesce, exact Bird/Eagle prefers Eagle.
            self.assertTrue(all(line.split()[1:] == ['0.3','0.4','0.4','0.4'] for line in rows))
            self.assertEqual(report['images_by_split'],{'train':1,'val':2})
            self.assertEqual(report['empty_labels_by_split']['val'],1)
            self.assertEqual(report['before_boxes_by_class']['train']['cat'],1)
            self.assertEqual(report['after_boxes_by_class']['train']['dog'],1)
            self.assertEqual(report['after_boxes_by_class']['train']['person'],1)
            self.assertEqual(report['identical_bird_eagle_boxes_resolved'],1)
            self.assertEqual(sum(report['excluded_official_boxes'].values()),2)
            self.assertEqual(len(list((args.yolo_output/'images').rglob('*.jpg'))),3)
            for image in images:
                self.assertTrue(os.path.samefile(image,args.yolo_output/'images'/image.parent.name/image.name))
            with (args.yolo_output/'unmapped_boxes.csv').open(newline='',encoding='utf-8') as stream:
                unknown=list(csv.DictReader(stream))
            self.assertEqual({row['official_class'] for row in unknown},{'Car','Pig','Human face'})
            self.assertEqual(len(unknown),4)
            self.assertNotIn(f'{99:016x}',{row['image_id'] for row in unknown})
            self.assertEqual({str(path):path.read_bytes() for path in args.images_from.rglob('*') if path.is_file()},original)
            self.assertIn('| 33 | dog | 0 | 1 | 0 | 1 | +1 |',(args.yolo_output/'REPORT.md').read_text(encoding='utf-8'))

    def test_actual_cli_local_only_mode_and_missing_metadata_do_not_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args,_=fixture(root)
            (args.output/'_metadata/train_boxes.csv').rename(args.output/'_metadata/saved.csv')
            command=[sys.executable,'-X','utf8',str(ROOT/'download_openimages.py'),
                     '--complete-labels','--output',str(args.output),'--images-from',str(args.images_from),
                     '--yolo-output',str(args.yolo_output)]
            result=subprocess.run(command,capture_output=True,encoding='utf-8')
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Local official annotation files missing',result.stderr)
            self.assertFalse(args.yolo_output.exists())
            (args.output/'_metadata/saved.csv').rename(args.output/'_metadata/train_boxes.csv')
            result=subprocess.run(command,capture_output=True,encoding='utf-8')
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((args.yolo_output/'REPORT.md').is_file())
            result=subprocess.run(command,capture_output=True,encoding='utf-8')
            self.assertNotEqual(result.returncode,0)
            self.assertIn('new output directory',result.stderr)

    def test_mapping_honors_current_animal_groups_and_explicit_ambiguities(self):
        names, resolve=mapper(ROOT/'configs/openimages_sentry46.yaml')
        self.assertEqual(len(names),46)
        for raw,target in [('Dog','dog'),('Woman','person'),('Zebra','horse'),('Cattle','cattle'),
                           ('Brown bear','bear'),('Goat','sheep')]:
            self.assertEqual(resolve(raw),(target,None))
        for raw in ('Car','Pig','Traffic light','Human face','Unknown furniture'):
            target,reason=resolve(raw)
            self.assertIsNone(target)
            self.assertTrue(reason)


if __name__ == '__main__':
    unittest.main()
