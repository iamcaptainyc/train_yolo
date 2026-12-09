from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import yaml

from animal_data import specs_from_args
from animal_index import build,connect
from animal_sampling import compile_policy,export,plan


def fixture(root,classes,counts,name='animals',**extra):
    root.mkdir(parents=True)
    images,annotations=[],[]
    for cid,(label,total) in enumerate(zip(classes,counts)):
        for j in range(total):
            iid=len(images); filename=f'{iid}.jpg'
            (root/filename).write_bytes(f'{name} {iid}'.encode())
            images.append({'id':iid,'file_name':filename,'width':100,'height':100})
            annotations.append({'id':iid,'image_id':iid,'category_id':cid,'bbox':[10,20,40,50]})
    path=root/'annotations.json'
    path.write_text(json.dumps({'images':images,'annotations':annotations,
                               'categories':[{'id':i,'name':n} for i,n in enumerate(classes)]}))
    return {'name':name,'family':name,'kind':'coco','images':str(root),'annotations':[str(path)],**extra}


def catalog():
    return {'nodes':{'fox':{},'red_fox':{'parent':'fox'},'arctic_fox':{'parent':'fox'},'rabbit':{},'bear':{}},'source_names':{}}


class AnimalDataTests(unittest.TestCase):
    def test_every_capped_species_prefers_mixed_images_before_pure_and_source_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preferred = fixture(root/'preferred',['rabbit','bear'],[6,6],name='animals')
            mixed = fixture(root/'mixed',['rabbit','bear'],[2,1],name='lila')
            path = Path(mixed['annotations'][0])
            data = json.loads(path.read_text())
            for image in data['images']:
                data['annotations'].append({'id':100+image['id'],'image_id':image['id'],
                    'category_id':1 if image['id'] < 2 else 0,'bbox':[40,40,10,10]})
            path.write_text(json.dumps(data))
            # Multiple same-species boxes must still count as a pure image.
            path = Path(preferred['annotations'][0])
            data = json.loads(path.read_text())
            data['annotations'].append({'id':100,'image_id':0,'category_id':0,'bbox':[40,40,10,10]})
            path.write_text(json.dumps(data))
            index = root/'index.sqlite'
            build(index,[preferred,mixed])
            base = {'groups':{'rabbit':{'members':['rabbit']},'bear':{'members':['bear']}},
                    'class_max_images':{'rabbit':4,'bear':5}, 'negative_fraction':0,
                    'source_priority':['animals','lila'], 'seed':42}
            def mixed_rows(chosen):
                return [row for row in chosen if len({name for name,_ in row['rows']}) > 1]
            for strategy in ('source_first','hierarchy_first'):
                policy = {**base,'sampling_priority':strategy}
                chosen,report,_ = plan(index,catalog(),policy,None)
                self.assertEqual(len(mixed_rows(chosen)),3)
                self.assertEqual(len(chosen),6)
                counts = Counter(name for row in chosen for name in {name for name,_ in row['rows']})
                self.assertEqual(counts,{'rabbit':4,'bear':5})
                self.assertEqual(report['class_limit_priority'],'mixed_first')
                scarce = {**policy,'class_max_images':{'rabbit':2,'bear':2}}
                chosen,_,_ = plan(index,catalog(),scarce,None)
                self.assertEqual(len(chosen),2)
                self.assertEqual(len(mixed_rows(chosen)),2)
                chosen,_,_ = plan(index,catalog(),policy,2)
                self.assertEqual(len(chosen),2)
                self.assertEqual(len(mixed_rows(chosen)),2)
                again,_,_ = plan(index,catalog(),policy,None)
                repeated,_,_ = plan(index,catalog(),policy,None)
                self.assertEqual([row['index_id'] for row in again],[row['index_id'] for row in repeated])

    def test_per_class_image_cap_full_and_budgeted_sampling_preserves_whole_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = fixture(root/'source', ['dog', 'cat'], [10,8], empty_images_are_negative=True)
            annotation = Path(spec['annotations'][0])
            data = json.loads(annotation.read_text())
            data['annotations'] = [row for row in data['annotations'] if row['image_id'] != 17]
            data['annotations'] += [
                {'id':100, 'image_id':0, 'category_id':0, 'bbox':[20,30,10,10]},
                {'id':101, 'image_id':1, 'category_id':1, 'bbox':[20,30,10,10]},
            ]
            annotation.write_text(json.dumps(data))
            index = root/'index.sqlite'
            build(index, [spec])
            cat = {'nodes':{'dog':{}, 'cat':{}}, 'source_names':{}}
            policy = {'groups':{'dog':{'members':['dog']}, 'cat':{'members':['cat']}},
                      'class_max_images':{'dog':3}, 'negative_fraction':0, 'seed':42}
            chosen, report, _ = plan(index, cat, policy, None)
            self.assertEqual(sum(any(n == 'dog' for n,_ in r['rows']) for r in chosen), 3)
            self.assertEqual(sum(not r['rows'] for r in chosen), 1)
            self.assertTrue(set(str(i) for i in range(10,17)) <= {r['relative'] for r in chosen})
            for record in chosen:
                if record['relative'] == '0': self.assertEqual(len(record['rows']), 2)
                if record['relative'] == '1': self.assertEqual({n for n,_ in record['rows']}, {'dog','cat'})
            again, _, _ = plan(index, cat, policy, None)
            self.assertEqual([r['index_id'] for r in chosen], [r['index_id'] for r in again])
            self.assertEqual(report['class_max_images'], {'dog':3})
            budgeted, _, _ = plan(index, cat, {**policy, 'class_max_images':{'dog':2}}, 8)
            self.assertEqual(len(budgeted), 8)  # The dog cap does not waste the remaining budget.
            self.assertLessEqual(sum(any(n == 'dog' for n,_ in r['rows']) for r in budgeted), 2)
            none, _, _ = plan(index, cat, {**policy, 'class_max_images':{'dog':0}}, None)
            self.assertTrue(all(all(n != 'dog' for n,_ in r['rows']) for r in none))
            self.assertEqual(len(none), 8)
            for limits in ({'typo':2}, {'dog':-1}, {'dog':True}, {'dog':1.5}):
                with self.assertRaisesRegex(ValueError, 'class_max_images'):
                    plan(index, cat, {**policy, 'class_max_images':limits}, None)

    def test_class_cap_cli_preview_export_and_report_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = fixture(root/'source', ['dog','cat'], [12,12])
            index = root/'index.sqlite'
            build(index, [spec])
            (root/'catalog.yaml').write_text(yaml.safe_dump({'nodes':{'dog':{},'cat':{}},'source_names':{}}))
            (root/'policy.yaml').write_text(yaml.safe_dump({'groups':{'dog':{'members':['dog']},'cat':{'members':['cat']}}}))
            script = Path(__file__).resolve().parents[1]/'animal_data.py'
            for command in ('preview','sample'):
                output = root/command
                result = subprocess.run([sys.executable, '-X', 'utf8', str(script), command,
                    '--index', str(index), '--catalog', str(root/'catalog.yaml'), '--policy', str(root/'policy.yaml'),
                    '--class-max-images', 'dog=4', '--output', str(output),
                    *(['--no-repair-images'] if command == 'sample' else [])], capture_output=True, encoding='utf-8')
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads((output/'report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['selected_images'], 16)
                self.assertEqual(report['class_max_images'], {'dog':4})
                self.assertIn('| dog | 4 | 4 |', (output/'REPORT.md').read_text(encoding='utf-8'))
                if command == 'sample':
                    self.assertEqual(sum(report['split']['class_image_counts']['dog'].values()), 4)
                    self.assertEqual(sum(report['split']['class_image_counts']['cat'].values()), 12)

    def test_class_cap_argument_parsing(self):
        from animal_data import parse_class_limits
        self.assertEqual(parse_class_limits(['dog=5000','cat=0']), {'dog':5000,'cat':0})
        for values in (['dog=1','dog=2'], ['dog=-1'], ['dog=1.5'], ['dog'], ['=3']):
            with self.assertRaises(ValueError): parse_class_limits(values)

    def test_source_config_selects_different_species_by_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = [fixture(root/name, ['red_fox','rabbit'], [4,4], name=name)
                     for name in ('first','second','unlisted')]
            path = Path(specs[0]['annotations'][0])
            annotations = json.loads(path.read_text())
            annotations['annotations'].append({'id':8,'image_id':0,'category_id':1,'bbox':[60,10,20,20]})
            path.write_text(json.dumps(annotations))
            index = root/'index.sqlite'
            build(index, specs)
            policy = {'groups':{'small_mammal':{'members':['fox','rabbit']}}, 'negative_fraction':0}
            source_config = {'source_members':{'first':['fox'], 'second':['rabbit']}}
            for name, config in [('policy',policy), ('catalog',catalog()), ('sources',source_config)]:
                (root/f'{name}.yaml').write_text(yaml.safe_dump(config))
            script = Path(__file__).resolve().parents[1]/'animal_data.py'
            command = [sys.executable, '-X', 'utf8', str(script), 'sample', '--index', str(index),
                '--policy', str(root/'policy.yaml'), '--catalog', str(root/'catalog.yaml'),
                '--source-config', str(root/'sources.yaml'), '--no-repair-images']
            result = subprocess.run(command+['--output', str(root/'out')],
                capture_output=True, encoding='utf-8')
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((root/'out/report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['source_members'], source_config['source_members'])
            self.assertEqual({(r['source'],r['concept']):r['selected_images'] for r in report['provenance']},
                             {('first','red_fox'):3, ('second','rabbit'):4})
            source_config['allowed_sources'] = ['first','second','unlisted']
            source_config['source_members'] = {'first':['fox']}
            (root/'sources.yaml').write_text(yaml.safe_dump(source_config))
            result = subprocess.run(command+['--output', str(root/'combined')],
                capture_output=True, encoding='utf-8')
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((root/'combined/report.json').read_text(encoding='utf-8'))
            self.assertEqual({(r['source'],r['concept']):r['selected_images'] for r in report['provenance']},
                             {('first','red_fox'):3, ('second','red_fox'):4, ('second','rabbit'):4,
                              ('unlisted','red_fox'):4, ('unlisted','rabbit'):4})
            selected, _, _ = plan(index, catalog(), {**policy, **source_config, 'allowed_sources':['second']}, 30)
            self.assertEqual(Counter(row['dataset'] for row in selected), {'second':8})
            with self.assertRaisesRegex(ValueError, 'Unknown or unindexed source_members'):
                plan(index, catalog(), {**policy,'source_members':{'typo':['fox']}}, 30)
            with self.assertRaisesRegex(ValueError, 'known catalog concepts'):
                plan(index, catalog(), {**policy,'source_members':{'first':['typo']}}, 30)

    def test_source_filter_profiles_and_cli_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            specs=[fixture(root/'a',['rabbit'],[6],name='ap10k'),
                   fixture(root/'b',['rabbit'],[6],name='animals'),
                   fixture(root/'c',['rabbit'],[6],name='caltech',family='lila')]
            index=root/'index.sqlite';build(index,specs)
            policy={'groups':{'rabbit':{'members':['rabbit']}},'negative_fraction':0}
            script=Path(__file__).resolve().parents[1]/'animal_data.py'
            (root/'policy.yaml').write_text(yaml.safe_dump(policy))
            (root/'catalog.yaml').write_text(yaml.safe_dump(catalog()))
            for profile,expected in [('sources_lila.yaml',{'caltech'}),('sources_ap10k_animals.yaml',{'ap10k','animals'})]:
                args=[sys.executable,str(script),'preview','--index',str(index),'--policy',str(root/'policy.yaml'),
                      '--catalog',str(root/'catalog.yaml'),'--source-config',str(script.parent/'configs'/profile),
                      '--output',str(root/profile)]
                result=subprocess.run(args,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                report=json.loads((root/profile/'report.json').read_text(encoding='utf-8'))
                self.assertEqual({r['source'] for r in report['provenance']},expected)
            policy['allowed_sources']=['caltech']
            selected,_,_=plan(index,catalog(),policy,30)
            self.assertEqual({r['dataset'] for r in selected},{'caltech'})
            policy['allowed_sources']=['misspelled']
            with self.assertRaisesRegex(ValueError,'Unknown or unindexed'): plan(index,catalog(),policy,30)
            args[-1]=str(root/'override')
            result=subprocess.run(args+['--only-sources','lila'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(json.loads((root/'override/report.json').read_text(encoding='utf-8'))['allowed_sources'],['lila'])

    def test_family_source_split_stats_counts_images_negatives_and_boxes(self):
        from animal_sampling import source_split_stats
        rows=[{'source':'caltech','image':'images/train/a.jpg','output_boxes':[(0,()),(0,())]},
              {'source':'swg','image':'images/train/b.jpg','output_boxes':[]},
              {'source':'ap10k','image':'images/val/c.jpg','output_boxes':[(0,())]}]
        stats=source_split_stats(rows,[{'name':'caltech','family':'lila'},{'name':'swg','family':'lila'}])
        self.assertEqual(stats['lila']['train'],{'images':2,'negative_images':1,'boxes':2})
        self.assertEqual(stats['lila']['test']['images'],0)
        self.assertEqual(stats['ap10k']['val']['images'],1)

    def test_changed_metadata_revalidated_inline_and_bad_dimensions_excluded(self):
        from PIL import Image
        from animal_index import stamp
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec=fixture(root/'s',['rabbit'],[5])
            for image in (root/'s').glob('*.jpg'):
                Image.new('RGB',(100,100)).save(image)
            index=root/'index.sqlite';build(index,[spec])
            Image.new('RGB',(100,100),(20,50,90)).save(root/'s/0.jpg')
            Image.new('RGB',(200,100)).save(root/'s/1.jpg')
            policy={'groups':{'rabbit':{'members':['rabbit']}},'negative_fraction':0}
            report=export(index,catalog(),policy,5,root/'out',repair_images=True)
            self.assertEqual(report['selected_images'],4)
            self.assertEqual(report['image_repair']['counts']['changed_metadata_refreshed'],1)
            self.assertEqual(report['excluded']['changed_image_dimension_mismatch'],1)
            self.assertFalse((root/'out/image_repair').exists())
            db=connect(index)
            saved=json.loads(db.execute('SELECT stamp FROM images WHERE original_id=?',('0',)).fetchone()[0]);db.close()
            self.assertEqual(saved,stamp(root/'s/0.jpg'))
            self.assertTrue((root/'s/1.jpg').exists())
            # Replaced inode is not silently trusted even if dimensions match.
            replacement=root/'replacement.jpg';Image.new('RGB',(100,100)).save(replacement)
            replacement.replace(root/'s/2.jpg')
            with self.assertRaisesRegex(ValueError,'Image replaced'):
                export(index,catalog(),policy,5,root/'replaced',repair_images=True)

    def test_lila_area_override_any_box_strict_boundary_and_negatives(self):
        from animal_data import area_ratio
        import argparse
        self.assertEqual(area_ratio('1/16'), .0625)
        for value in ('nan', '1/0', '-0.1', '1', '2'):
            with self.assertRaises(argparse.ArgumentTypeError): area_ratio(value)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            spec=fixture(root/'source',['rabbit'],[4],name='lila')
            spec['empty_images_are_negative']=True
            annotation=Path(spec['annotations'][0])
            data=json.loads(annotation.read_text())
            data['annotations'][0]['bbox']=[0,0,25,25]  # exactly 1/16: exclude
            data['annotations'][1]['bbox']=[0,0,10,10]  # small box retained with large one
            data['annotations'].append({'id':10,'image_id':1,'category_id':0,'bbox':[0,0,50,50]})
            data['annotations']=[a for a in data['annotations'] if a['image_id']!=3]
            annotation.write_text(json.dumps(data))
            index=root/'index.sqlite';build(index,[spec])
            policy={'groups':{'rabbit':{'members':['rabbit']}},'negative_fraction':.2,'lila_min_area':.0625}
            chosen,report,_=plan(index,catalog(),policy,10)
            self.assertEqual({r['relative'] for r in chosen},{'1','2','3'})
            self.assertEqual(len(next(r for r in chosen if r['relative']=='1')['rows']),2)
            self.assertEqual(report['lila_min_area'],.0625)
            (root/'catalog.yaml').write_text(yaml.safe_dump(catalog()))
            (root/'policy.yaml').write_text(yaml.safe_dump(policy))
            for n,flag in enumerate(('--lila-min-area','--lila-ratio','--lila_ratio')):
                output=root/f'preview{n}'
                result=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'animal_data.py'),
                    'preview','--index',str(index),'--catalog',str(root/'catalog.yaml'),
                    '--policy',str(root/'policy.yaml'),'--output',str(output),flag,'0','--max-images','10','--no-source-first'],
                    capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                cli_report=json.loads((output/'report.json').read_text(encoding='utf-8'))
                self.assertEqual(cli_report['lila_min_area'],0)
                self.assertEqual(cli_report['selected_images'],4)
                self.assertEqual(cli_report['sampling_priority'],'hierarchy_first')
            policy['lila_min_area']=0
            chosen,_,_=plan(index,catalog(),policy,10)
            self.assertEqual(len(chosen),4)
            policy['lila_min_area']=1
            with self.assertRaises(ValueError): plan(index,catalog(),policy,10)

    def test_raw_index_keeps_unmapped_classes_update_and_atomic_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); spec=fixture(root/'source',['red fox','rabbit','unknown'],[8,8,3])
            path=root/'index.sqlite'
            self.assertEqual(build(path,[spec])[0]['images'],19)
            self.assertEqual(build(path,[spec])[0]['status'],'unchanged')
            db=connect(path)
            self.assertEqual(db.execute('SELECT count(*) FROM categories').fetchone()[0],3);db.close()
            annotation=Path(spec['annotations'][0]); content=json.loads(annotation.read_text())
            content['annotations'][0]['image_id']=99999
            annotation.write_text(json.dumps(content))
            with self.assertRaises(ValueError): build(path,[spec])
            db=connect(path);self.assertEqual(db.execute('SELECT count(*) FROM images').fetchone()[0],19);db.close()

    def test_recursive_balance_not_flat_leaf_balance_and_reusable_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); spec=fixture(root/'source',['red fox','arctic fox','rabbit'],[20,20,20])
            path=root/'index.sqlite';build(path,[spec])
            policy={'groups':{'small':{'members':['fox','rabbit']}},'negative_fraction':0,'seed':2}
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            chosen,report,_=plan(path,catalog(),policy,12)
            fine=Counter(concept for r in chosen for _,_,concept,_ in r['origins'])
            self.assertEqual(fine,{'rabbit':6,'red_fox':3,'arctic_fox':3})
            another={'groups':{'foxes':{'members':['fox']},'rabbits':{'members':['rabbit']}},'negative_fraction':0}
            selected,_,_=plan(path,catalog(),another,10)
            self.assertEqual(Counter(n for r in selected for n,_ in r['rows']),{'foxes':5,'rabbits':5})
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)

    def test_source_priority_before_fine_class_coverage_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=fixture(root/'a',['red fox'],[20],name='ap10k')
            b=fixture(root/'b',['rabbit','red fox'],[2,20],name='lila')
            path=root/'index.sqlite';build(path,[a,b])
            policy={'groups':{'small':{'members':['fox','rabbit']}},'negative_fraction':0}
            chosen,_,_=plan(path,catalog(),policy,10)
            self.assertEqual(Counter(r['dataset'] for r in chosen),{'ap10k':10})
            chosen,_,_=plan(path,catalog(),policy,25)
            self.assertEqual(Counter(r['dataset'] for r in chosen),{'ap10k':20,'lila':5})
            policy['sampling_priority']='hierarchy_first'
            chosen,_,_=plan(path,catalog(),policy,10)
            self.assertEqual(Counter(r['dataset'] for r in chosen),{'ap10k':8,'lila':2})

    def test_output_links_geometry_reports_and_group_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); spec=fixture(root/'source',['red fox','rabbit'],[20,20])
            data=json.loads(Path(spec['annotations'][0]).read_text())
            for im in data['images']: im['camera_id']=im['id']//2
            Path(spec['annotations'][0]).write_text(json.dumps(data))
            index=root/'index.sqlite';build(index,[spec])
            policy={'groups':{'small':{'members':['fox','rabbit']}},'negative_fraction':0}
            report=export(index,catalog(),policy,20,root/'out',27)
            self.assertEqual(report['selected_images'],20)
            self.assertEqual(report['split']['group_overlap'],0)
            self.assertEqual(report['audited_boxes'],20)
            self.assertFalse((root/'out/INCOMPLETE.txt').exists())
            config=yaml.safe_load((root/'out/data.yaml').read_text())
            self.assertEqual(config['names'][27],'small')
            stamps={p.stat().st_ino:p for p in (root/'source').glob('*.jpg')}
            for image in (root/'out/images').rglob('*.jpg'):
                self.assertTrue(os.path.samefile(image,stamps[image.stat().st_ino]))
            for label in (root/'out/labels').rglob('*.txt'):
                self.assertEqual(label.read_text(),'27 0.300000000000 0.450000000000 0.400000000000 0.500000000000\n')
            self.assertTrue(report['provenance'])
            self.assertEqual(sum(report['split_image_counts'].values()),20)
            markdown=(root/'out/REPORT.md').read_text(encoding='utf-8')
            self.assertIn('类别数：**1**',markdown)
            self.assertIn('| **总计** | **20** |',markdown)
            self.assertIn('## 来源和划分',markdown)
            self.assertEqual(sum(r['images'] for r in report['source_split_stats']['animals'].values()),20)
            self.assertEqual(sum(r['boxes'] for r in report['source_split_stats']['animals'].values()),20)
            self.assertNotIn('原始细类与来源',markdown)
            self.assertIn('原始细类与来源',(root/'out/REPORT_APPENDIX.md').read_text(encoding='utf-8'))
            # Refresh old exports using selection metadata, without reading image bytes.
            del report['split_image_counts'];del report['negative_images']
            (root/'out/report.json').write_text(json.dumps(report),encoding='utf-8')
            result=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'animal_data.py'),
                'report','--dataset',str(root/'out')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(markdown,(root/'out/REPORT.md').read_text(encoding='utf-8'))

    def test_source_first_preserves_output_class_balance_and_animals_before_lila(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            specs=[fixture(root/'a',['red fox'],[20],name='ap10k'),
                   fixture(root/'b',['rabbit'],[20],name='animals'),
                   fixture(root/'c',['rabbit','bear'],[20,20],name='lila')]
            index=root/'index.sqlite';build(index,specs)
            policy={'groups':{'small':{'members':['fox','rabbit']},'bear':{'members':['bear']}},'negative_fraction':0}
            chosen,report,_=plan(index,catalog(),policy,20)
            self.assertEqual(Counter(n for r in chosen for n,_ in r['rows']),{'small':10,'bear':10})
            self.assertEqual(Counter(r['dataset'] for r in chosen),{'ap10k':10,'lila':10})
            chosen,report,_=plan(index,catalog(),policy,50)
            self.assertEqual(Counter(r['dataset'] for r in chosen),{'ap10k':20,'animals':10,'lila':20})
            self.assertEqual(sum(r['selected_images'] for r in report['provenance']),50)

    def test_catalog_cycles_overlaps_and_unknown_members_rejected(self):
        for cat,policy in [({'nodes':{'a':{'parent':'a'}}},{'groups':{'x':{'members':['a']}}}),
            (catalog(),{'groups':{'x':{'members':['fox']},'y':{'members':['red_fox']}}}),
            (catalog(),{'groups':{'x':{'members':['missing']}}})]:
            with self.assertRaises(ValueError):compile_policy(cat,policy)

    def test_unmapped_mixed_image_excluded_and_invalid_records_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec=fixture(root/'s',['rabbit','unknown'],[10,3])
            p=Path(spec['annotations'][0]);data=json.loads(p.read_text())
            data['annotations'].append({'id':100,'image_id':0,'category_id':1,'bbox':[1,1,10,10]})
            data['annotations'][1]['bbox']=[-5,0,10,10]
            p.write_text(json.dumps(data));index=root/'index.sqlite';build(index,[spec])
            policy={'groups':{'small':{'members':['rabbit']}},'negative_fraction':0}
            chosen,report,_=plan(index,catalog(),policy,100)
            self.assertEqual(len(chosen),8)
            self.assertEqual(len(report['index_errors']),1)
            self.assertTrue(report['excluded'])

    def test_existing_source_changes_prevent_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec=fixture(root/'s',['rabbit'],[10]);index=root/'index.sqlite';build(index,[spec])
            Path(spec['annotations'][0]).write_text(Path(spec['annotations'][0]).read_text()+' ')
            policy={'groups':{'small':{'members':['rabbit']}},'negative_fraction':0}
            with self.assertRaisesRegex(ValueError,'Source changed'):
                export(index,catalog(),policy,8,root/'out')
            self.assertFalse((root/'out').exists())

    def test_actual_cli_manifest_index_preview_and_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec=fixture(root/'s',['rabbit'],[12])
            from PIL import Image
            for image in (root/'s').glob('*.jpg'):
                Image.new('RGB',(100,100),(30,70,90)).save(image)
            (root/'sources.yaml').write_text(yaml.safe_dump({'sources':[spec]}))
            (root/'catalog.json').write_text(json.dumps(catalog()))
            (root/'policy.yaml').write_text(yaml.safe_dump({'groups':{'small':{'members':['rabbit']}},'negative_fraction':0}))
            script=Path(__file__).resolve().parents[1]/'animal_data.py'
            def run(args):
                result=subprocess.run([sys.executable,'-X','utf8',str(script),*map(str,args)],capture_output=True,encoding='utf-8')
                self.assertEqual(result.returncode,0,result.stderr)
            run(['index','--index',root/'index.sqlite','--sources',root/'sources.yaml'])
            for command in ('preview','sample'):
                run([command,'--index',root/'index.sqlite','--catalog',root/'catalog.json','--policy',root/'policy.yaml',
                     '--max-images','10','--output',root/command,'--source-first'])
                self.assertEqual(json.loads((root/command/'report.json').read_text(encoding='utf-8'))['sampling_priority'],'source_first')
            self.assertFalse((root/'preview/images').exists())
            self.assertTrue((root/'sample/data.yaml').exists())
            report=json.loads((root/'sample/report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['image_repair']['counts'],{'healthy':10})

    def test_uncapped_cli_keeps_all_eligible_positives_and_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = fixture(root / 'source', ['rabbit', 'bear', 'fox'], [6, 2, 1], empty_images_are_negative=True)
            duplicate = root / 'source' / '5.jpg'
            duplicate.unlink()
            os.link(root / 'source' / '1.jpg', duplicate)
            annotation = Path(spec['annotations'][0])
            data = json.loads(annotation.read_text())
            data['annotations'] = [box for box in data['annotations'] if box['image_id'] != 0]
            annotation.write_text(json.dumps(data))
            index = root / 'index.sqlite'
            build(index, [spec])
            policy = {'groups': {'rabbit': {'members': ['rabbit']}, 'bear': {'members': ['bear']}},
                      'negative_fraction': 0}
            (root / 'catalog.yaml').write_text(yaml.safe_dump(catalog()))
            (root / 'policy.yaml').write_text(yaml.safe_dump(policy))
            script = Path(__file__).resolve().parents[1] / 'animal_data.py'
            flags = ['--index', str(index), '--catalog', str(root / 'catalog.yaml'),
                     '--policy', str(root / 'policy.yaml')]
            for command, name, extra in (('preview', 'preview', []), ('preview', 'explicit_all', ['--all-images']),
                                         ('sample', 'sample', ['--no-repair-images'])):
                output = root / name
                result = subprocess.run(
                    [sys.executable, '-X', 'utf8', str(script), command, *flags, '--output', str(output), *extra],
                    capture_output=True, encoding='utf-8',
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads((output / 'report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['selected_images'], 7)
                self.assertIsNone(report['maximum_images'])
                self.assertEqual(report['sampling_priority'], 'all')
                self.assertEqual(report['excluded'], {'animals/fox': 1, 'duplicate_images': 1})
                self.assertEqual({tuple(row['path']): row['selected_images'] for row in report['hierarchy_sampling']
                                  if len(row['path']) == 1}, {('rabbit',): 4, ('bear',): 2})
            self.assertEqual(report['negative_images'], 1)
            self.assertEqual(report['split']['group_overlap'], 0)
            self.assertEqual(len(list((output / 'images').rglob('*.jpg'))), 7)
            self.assertEqual(sum(not p.read_text() for p in (output / 'labels').rglob('*.txt')), 1)

    def test_global_box_area_filters_exact_boundary_and_exports_whole_images_without_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            animals = fixture(root / 'animals', ['rabbit', 'bear'], [4, 0], empty_images_are_negative=True)
            lila = fixture(root / 'lila', ['rabbit'], [1], name='lila')
            for spec, boxes in ((animals, [[10, 10, 10, 10], [10, 10, 9, 10], [10, 10, 11, 10]]),
                                (lila, [[10, 10, 20, 10]])):
                annotation = Path(spec['annotations'][0])
                data = json.loads(annotation.read_text())
                data['annotations'] = data['annotations'][:len(boxes)]
                for item, box in zip(data['annotations'], boxes):
                    item['bbox'] = box
                if spec == animals:
                    data['annotations'].append({'id': 4, 'image_id': 2, 'category_id': 0, 'bbox': [50, 50, 2, 4]})
                    data['annotations'].append({'id': 5, 'image_id': 2, 'category_id': 1, 'bbox': [60, 60, 3, 4]})
                annotation.write_text(json.dumps(data))
            index = root / 'index.sqlite'
            build(index, [animals, lila])
            policy = {'groups': {'rabbit': {'members': ['rabbit']}, 'bear': {'members': ['bear']}}, 'lila_min_area': 0.0625}
            (root / 'catalog.yaml').write_text(yaml.safe_dump(catalog()))
            (root / 'policy.yaml').write_text(yaml.safe_dump(policy))
            script = Path(__file__).resolve().parents[1] / 'animal_data.py'

            def run(command, name, *flags):
                output = root / name
                args = [command, '--index', str(index), '--catalog', str(root / 'catalog.yaml'),
                        '--policy', str(root / 'policy.yaml'), '--output', str(output), *flags]
                result = subprocess.run([sys.executable, '-X', 'utf8', str(script), *args],
                                        capture_output=True, encoding='utf-8')
                self.assertEqual(result.returncode, 0, result.stderr)
                return json.loads((output / 'report.json').read_text(encoding='utf-8'))

            capped = run('preview', 'capped', '--min-box-area', '1/100', '--max-images', '1')
            self.assertEqual(capped['maximum_images'], 1)
            self.assertEqual(capped['selected_images'], 1)
            for command, extra in (('preview', []), ('sample', ['--no-repair-images'])):
                report = run(command, command, '--min-box-area', '1/100', *extra)
                self.assertIsNone(report['maximum_images'])
                self.assertEqual(report['min_box_area'], '1/100')
                self.assertEqual(report['selected_images'], 2)
                self.assertEqual(report['excluded']['min_box_area_filter'], 3)
                self.assertEqual(report['box_area_by_class'], {
                    'rabbit': {'above': 2, 'equal': 1, 'below': 1},
                    'bear': {'above': 0, 'equal': 0, 'below': 1},
                })
                self.assertIn('| rabbit | 2 | 1 | 1 |', (root / command / 'REPORT.md').read_text(encoding='utf-8'))
            self.assertEqual(report['negative_images'], 0)
            labels = [p.read_text().splitlines() for p in (root / 'sample' / 'labels').rglob('*.txt')]
            self.assertEqual(sorted(map(len, labels)), [1, 3])
            self.assertTrue(any(line.endswith('0.020000000000 0.040000000000') for rows in labels for line in rows))
            stricter = run('preview', 'strict_lila', '--min-box-area', '0.01', '--lila-ratio', '1/16')
            self.assertEqual(stricter['selected_images'], 1)
            self.assertEqual(stricter['excluded']['lila_area_filter'], 1)
            no_matches = run('preview', 'no_matches', '--min-box-area', '0.9')
            self.assertEqual(no_matches['selected_images'], 0)
            self.assertEqual(no_matches['box_area_by_class']['rabbit']['below'], 4)
            scoped = run('sample', 'scoped', '--min-box-area', '1/100', '--min-box-area-classes', 'bear',
                         '--no-repair-images')
            self.assertEqual(scoped['selected_images'], 3)
            self.assertEqual(scoped['negative_images'], 1)
            self.assertEqual(scoped['excluded']['lila_area_filter'], 1)
            self.assertEqual(scoped['excluded']['min_box_area_filter'], 1)
            self.assertEqual(scoped['box_area_by_class'], {'bear': {'above': 0, 'equal': 0, 'below': 1}})
            self.assertEqual(scoped['min_box_area_classes'], ['bear'])
            kept = [json.loads(line)['original_id'] for line in (root / 'scoped/selection.jsonl').read_text().splitlines()]
            self.assertCountEqual(kept, ['0', '1', '3'])

    def test_new_sources_use_original_yolo_ids_and_camping19_mapping(self):
        configs = Path(__file__).resolve().parents[1] / 'configs'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'configs' / 'sources_openimages_coco_donanet.yaml'
            manifest.parent.mkdir()
            manifest.write_bytes((configs / manifest.name).read_bytes())
            specs = specs_from_args(SimpleNamespace(sources=manifest, ap10k=None, animals=None, lila_source=None))
            self.assertEqual([spec['name'] for spec in specs], ['openimages', 'coco', 'donanet'])
            datasets = {
                'openimages': (['tiger', 'cattle'], (0, 1)),
                'coco': ({0: 'cow', 1: 'cat'}, (0, 1)),
                'donanet': ({cid: name for cid, name in enumerate(sorted(
                    yaml.safe_load((configs / 'camping19.yaml').read_text())['groups']))}, (14, 17)),
            }
            originals = {}
            for spec in specs:
                source = spec['name']
                yaml_path = Path(spec['yaml'])
                self.assertTrue(yaml_path.is_relative_to(root / 'yolo_datasets'))
                dataset = yaml_path.parent
                (dataset / 'images/train').mkdir(parents=True)
                (dataset / 'labels/train').mkdir(parents=True)
                names, class_ids = datasets[source]
                train = './train.txt' if source == 'coco' else 'images/train'
                config = {'path': '.', 'train': train, 'names': names}
                original = json.dumps(config) if source == 'coco' else yaml.safe_dump(config)
                yaml_path.write_text(original, encoding='utf-8')
                originals[yaml_path] = original
                images = []
                for cid in class_ids:
                    image = f'images/train/{cid}.jpg'
                    (dataset / image).write_bytes(f'{source} {cid}'.encode())
                    (dataset / f'labels/train/{cid}.txt').write_text(f'{cid} 0.4 0.5 0.2 0.3\n')
                    images.append(image)
                if source == 'coco':
                    (dataset / 'train.txt').write_text('\n'.join(images))

            index = root / 'index.sqlite'
            self.assertEqual([entry['images'] for entry in build(index, specs)], [2, 2, 2])
            catalog_data = json.loads((configs / 'animal_catalog.json').read_text(encoding='utf-8'))
            policy = yaml.safe_load((configs / 'camping19.yaml').read_text())
            picked, _, _ = plan(index, catalog_data, policy, 10)
            self.assertEqual(Counter((record['dataset'], name) for record in picked for name, _ in record['rows']), {
                ('openimages', 'tiger'): 1, ('openimages', 'cattle'): 1,
                ('coco', 'cattle'): 1, ('coco', 'cat'): 1,
                ('donanet', 'small_mammal'): 1, ('donanet', 'wild_boar'): 1,
            })
            output = root / 'output'
            export(index, catalog_data, policy, 10, output)
            labels = Counter(path.read_text().split()[0] for path in (output / 'labels').rglob('*.txt'))
            self.assertEqual(labels, {'0': 1, '1': 2, '2': 1, '3': 1, '4': 1})
            self.assertEqual({path: path.read_text(encoding='utf-8') for path in originals}, originals)

    def test_inline_repair_hardlinks_deletion_and_final_counts(self):
        from PIL import Image
        from unittest.mock import patch
        from repair_images import inspect_image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec=fixture(root/'s',['rabbit'],[5])
            for image in (root/'s').glob('*.jpg'):
                Image.new('RGB',(100,100),(30,70,90)).save(image)
            damaged=root/'s/0.jpg'
            damaged.write_bytes(damaged.read_bytes()[:-2])
            alias=root/'alias.jpg';os.link(damaged,alias)
            (root/'s/1.jpg').write_bytes(b'not an image')
            healthy = root/'s/2.jpg'
            original = (healthy.read_bytes(), healthy.stat().st_mtime_ns)
            index=root/'index.sqlite';build(index,[spec])
            policy={'groups':{'rabbit':{'members':['rabbit']}},'negative_fraction':0}
            report=export(index,catalog(),policy,5,root/'out',repair_images=True,repair_workers=2)
            self.assertEqual((healthy.read_bytes(), healthy.stat().st_mtime_ns), original)
            self.assertEqual(report['selected_images'],4)
            self.assertEqual(report['image_repair']['counts'],{'healthy':3,'repaired':1,'deleted':1})
            self.assertFalse((root/'out/image_repair').exists())
            self.assertFalse((root/'out/.repair-recovery').exists())
            self.assertEqual(len(list((root/'out/images').rglob('*.jpg'))),4)
            self.assertEqual(sum(report['split_image_counts'].values()),4)
            self.assertEqual(sum(report['split']['class_image_counts']['rabbit'].values()),4)
            self.assertEqual(report['provenance'][0]['selected_images'],4)
            self.assertEqual(len(list((root/'out/labels').rglob('*.txt'))),4)
            self.assertEqual(len((root/'out/selection.jsonl').read_text().splitlines()),4)
            self.assertTrue(os.path.samefile(alias,damaged))
            self.assertTrue(alias.read_bytes().endswith(b'\xff\xd9'))
            self.assertTrue((root/'s/1.jpg').exists())
            # A second extraction must accept the stamps changed by our own repair.
            with patch('repair_images.inspect_image',wraps=inspect_image) as check:
                export(index,catalog(),policy,5,root/'again',repair_images=True)
                self.assertEqual(check.call_count,5)
            # Standalone repair also refreshes the new compact animal report.
            from repair_dataset_report import refresh_dataset_reports
            victim=next((root/'out/images').rglob('*.jpg'))
            victim.write_bytes(b'broken')
            operations=root/'standalone/operations'
            self.assertEqual(inspect_image(victim,operations=operations)['status'],'deleted')
            refresh_dataset_reports([root/'out'],operations)
            refreshed=json.loads((root/'out/report.json').read_text(encoding='utf-8'))
            self.assertEqual(refreshed['selected_images'],3)
            self.assertEqual(sum(r['images'] for r in refreshed['source_split_stats']['animals'].values()),3)
            self.assertEqual(sum(refreshed['split_image_counts'].values()),3)
            self.assertEqual(refreshed['provenance'][0]['selected_images'],3)
            self.assertEqual(len((root/'out/selection.jsonl').read_text().splitlines()),3)

    def test_shipped_19_policy_compiles_and_preserves_required_exclusions(self):
        root=Path(__file__).resolve().parents[1]
        cat=json.loads((root/'configs/animal_catalog.json').read_text(encoding='utf-8'))
        policy=yaml.safe_load((root/'configs/camping19.yaml').read_text())
        result=compile_policy(cat,policy)
        self.assertEqual(len(policy['groups']),19)
        for name in ('cougar','puma','mountain_lion'):
            self.assertEqual(result[name][0],'leopard')
        self.assertEqual(result['lion'][0],'lion')
        for excluded in ('camel','pig','squirrel','turtle','panda','galago','mouse','mole',
                         'tree_shrew','hedgehog','western_spotted_skunk','weasel','back_striped_weasel',
                         'unidentified_weasel','yellow_bellied_weasel','weasel_family','bamboo_rat',
                         'mongoose','marten','hog_badger','muntjac','large_antlered_muntjac',
                         'red_muntjac','roosevelt_muntjac'):
            self.assertNotIn(excluded,result)
        self.assertEqual(result['eagle'][0],'eagle')
        self.assertEqual(result['owl'][0],'bird')
        self.assertEqual(result['fox'][0],'small_mammal')
        self.assertEqual(result['badger'][0],'small_mammal')
        self.assertEqual(result['white_tailed_deer'][0],'deer')
        self.assertEqual(result['eurasian_wild_pig'][0],'wild_boar')
        for name in ('crab_eating_mongoose','yellow_throated_marten','civet','large_indian_civet',
                     'spotted_linsang','beaver','mink','opossum','porcupine','rabbit','striped_skunk'):
            self.assertEqual(result[name][0],'small_mammal',name)
        variant=yaml.safe_load((root/'configs/camping21.yaml').read_text(encoding='utf-8'))
        self.assertEqual(len(variant['groups']),21)
        mapped=compile_policy(cat,variant)
        expected={}
        for name,(group,path) in result.items():
            branch = path[1]
            if group=='small_mammal' and branch in ('porcupine', 'donanet_small_mammal'):
                continue
            expected[name] = branch if group=='small_mammal' and branch in ('fox','rabbit') else group
        self.assertEqual({name:group for name,(group,_) in mapped.items()},expected)
        self.assertNotIn('donanet_small_mammal', mapped)

    def test_size_tag_balances_member_families_despite_different_leaf_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            classes=['mongoose_a','mongoose_b','mongoose_c','weasel_a','civet_a']
            cat={'nodes':{n:{'tags':['small']} for n in ('mongoose','weasel','civet')}}
            for name in classes:cat['nodes'][name]={'parent':name.split('_')[0]}
            spec=fixture(root/'s',classes,[20]*5);index=root/'index.sqlite';build(index,[spec])
            policy={'groups':{'small':{'member_tag':'small'}},'negative_fraction':0}
            chosen,_,_=plan(index,cat,policy,12)
            counts=Counter(concept.split('_')[0] for r in chosen for _,_,concept,_ in r['origins'])
            self.assertEqual(counts,{'mongoose':4,'weasel':4,'civet':4})

    def test_refresh_preserves_seeded_selection_across_source_id_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            a=fixture(root/'a',['red fox','rabbit'],[20,20],name='ap10k')
            b=fixture(root/'b',['red fox','rabbit'],[20,20],name='animals')
            index=root/'index.sqlite';build(index,[a,b])
            policy={'groups':{'small':{'members':['fox','rabbit']}},'negative_fraction':0}
            before,_,_=plan(index,catalog(),policy,10)
            build(index,[a],refresh=True)
            after,_,_=plan(index,catalog(),policy,10)
            self.assertEqual({str(r['image']) for r in before},{str(r['image']) for r in after})

    def test_raw_geometry_evidence_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec=fixture(root/'s',['rabbit'],[10]);index=root/'index.sqlite';build(index,[spec])
            db=connect(index)
            db.execute('UPDATE boxes SET coords=?',(json.dumps(['.4','.4','.2','.2']),));db.commit();db.close()
            with self.assertRaisesRegex(ValueError,'evidence'):
                export(index,catalog(),{'groups':{'small':{'members':['rabbit']}},'negative_fraction':0},10,root/'out')

    def test_multi_class_image_counts_once_and_keeps_every_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);spec=fixture(root/'s',['rabbit','bear'],[3,3]);p=Path(spec['annotations'][0])
            data=json.loads(p.read_text())
            for im in data['images']:
                data['annotations'].append({'id':100+im['id'],'image_id':im['id'],'category_id':1 if im['id']<3 else 0,'bbox':[40,40,10,10]})
            p.write_text(json.dumps(data));index=root/'index.sqlite';build(index,[spec])
            policy={'groups':{'small':{'members':['rabbit']},'large':{'members':['bear']}},'negative_fraction':0}
            chosen,report,_=plan(index,catalog(),policy,1)
            self.assertEqual(len(chosen),1)
            self.assertEqual(report['selected_images'],1)
            self.assertEqual(len(chosen[0]['rows']),2)
            self.assertEqual({n for n,_ in chosen[0]['rows']},{'small','large'})

    def test_yolo_adapter_preserves_original_coordinate_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'yolo';source.mkdir()
            for split in ('train','val','test'):
                (source/'images'/split).mkdir(parents=True);(source/'labels'/split).mkdir(parents=True)
                (source/'images'/split/'a.jpg').write_bytes(split.encode())
                (source/'labels'/split/'a.txt').write_text('7 0.50000 0.5 0.2 0.3\n')
            (source/'data.yaml').write_text(yaml.safe_dump({'names':{7:'rabbit'},'train':'images/train','val':'images/val','test':'images/test'}))
            spec={'name':'yolo','kind':'yolo','yaml':str(source/'data.yaml')};index=root/'index.sqlite';build(index,[spec])
            export(index,catalog(),{'groups':{'small':{'members':['rabbit']}},'negative_fraction':0},3,root/'out')
            for label in (root/'out/labels').rglob('*.txt'):
                self.assertEqual(label.read_text(),'0 0.50000 0.5 0.2 0.3\n')
            self.assertEqual(len((root/'out/selection.jsonl').read_text().splitlines()),3)


if __name__=='__main__':unittest.main()
