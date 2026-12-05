"""Synthetic data only: original labels/row identity, bytes and cohort compatibility."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from defactify_eval import test_rows as original_rows, DefactifyImages, digest, pixels, eligible_rows
from evaluate_handoff import cohort_metrics
from extract_features import image_transform


class DefactifyTests(unittest.TestCase):
    def test_caption_match_is_informational_not_automatic_exclusion(self):
        row=dict(id='test:1',exclusions=[],review_flags=['cross_split_caption_match'])
        self.assertEqual(eligible_rows([row]),[row])

    def test_review_cannot_override_exact_overlap(self):
        row=dict(id='test:1',exclusions=['actual_fitting_or_selection_image_overlap'],
                 review_flags=['cross_split_caption_match'],caption_review=dict(decision='keep',reason='Keep requested'))
        self.assertEqual(eligible_rows([row]),[])

    def fixture(self,root,label=1):
        buffer=io.BytesIO();Image.new('RGB',(280,240),(30,80,120)).save(buffer,format='JPEG')
        raw=buffer.getvalue()
        row=dict(Caption='a synthetic fixture',Image=dict(bytes=raw,path=None),Label_A=int(label!=0),Label_B=label)
        for split in ['train','validation','test']:
            pq.write_table(pa.Table.from_pylist([row]),root/f'{split}-00000-of-00001.parquet')
        return raw

    def test_shuffled_labels_and_stable_shard_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);raw=self.fixture(root,label=5)
            path,offset,row=next(original_rows(root))
            self.assertEqual(offset,0);self.assertEqual(path.name,'test-00000-of-00001.parquet')
            self.assertEqual(row['Label_B'],5)
            rows=[dict(id=path.name+':0',sha256=digest(raw),source='midjourney',target=1)]
            tensor,i=next(iter(DefactifyImages(root,rows,'deit3')))
            with Image.open(io.BytesIO(raw)) as image:expected=image_transform('deit3')(image)
            np.testing.assert_array_equal(tensor.numpy(),expected.numpy());self.assertEqual(i,0)
            rows[0]['sha256']='wrong'
            with self.assertRaises(ValueError):next(iter(DefactifyImages(root,rows,'deit3')))

    def test_bad_original_label_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fixture(root,label=6)
            with self.assertRaises(ValueError):next(original_rows(root))

    def test_source_specific_cohorts_no_fictitious_qwen(self):
        records=[dict(source='real',target=0,probability=.1,logit=-2.),
                 dict(source='sd21',target=1,probability=.9,logit=2.),
                 dict(source='midjourney',target=1,probability=.05,logit=-3.)]
        result=cohort_metrics(records,'defactify')
        self.assertEqual(set(result),{'all_generators','sd21','midjourney'})
        self.assertEqual(result['all_generators']['auroc'],.5)
        self.assertEqual(result['all_generators']['balanced_accuracy'],.75)
        self.assertEqual(result['sd21']['auroc'],1.)
        self.assertEqual(result['midjourney']['auroc'],0.)

    def test_pixel_hash_checks_dimensions_and_decoded_content(self):
        a=io.BytesIO();b=io.BytesIO()
        Image.new('RGB',(24,32),'red').save(a,format='PNG')
        Image.new('RGB',(32,24),'red').save(b,format='PNG')
        self.assertNotEqual(pixels(a.getvalue()),pixels(b.getvalue()))

    def test_existing_bootstrap_supports_shared_family_universe(self):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'analysis/2_bootstrap_cis.py'
        spec=importlib.util.spec_from_file_location('defactify_bootstrap_test',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        records=[dict(id=f'{g}/{y}',content_group_id=g,target=y,probability=.9 if y else .1)
                 for g in ['a','b'] for y in [0,1]]
        a=module.bootstrap_metrics(records,20,42,['a','b','absent'])
        b=module.bootstrap_metrics(records,20,42,['a','b','absent'])
        for first,second in zip(a,b):np.testing.assert_array_equal(first,second)


if __name__=='__main__':unittest.main()
