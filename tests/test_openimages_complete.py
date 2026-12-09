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

from openimages_complete import complete_local_annotations, mapper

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
