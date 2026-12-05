import sys
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from jpeg_validation import prepared_metrics, metric_values, crops, recompress, validate_rows


class JPEGValidationTests(unittest.TestCase):
    def test_weighted_ties_match_sklearn(self):
        y=np.array([0,1,0,1,0,1]);v=np.array([0.,0.,1.,1.,-2.,2.])
        evaluate=prepared_metrics(y,v)
        for w in [np.ones(6),np.array([2.,2.,0.,0.,3.,3.])]:
            expected=metric_values(y,v,w);actual=evaluate(w)
            for key in expected:self.assertAlmostEqual(expected[key],actual[key],places=12)
        self.assertEqual(prepared_metrics(y,np.zeros(6))(np.ones(6))['auroc'],.5)

    def test_family_weights_preserve_pairing(self):
        y=np.array([0,1,0,1]);a=np.array([-2.,2.,-1.,1.]);b=a.copy()
        families=np.array([0,0,1,1])
        for counts in [np.array([2,0]),np.array([0,2]),np.array([1,1])]:
            self.assertEqual(prepared_metrics(y,a)(counts[families]),prepared_metrics(y,b)(counts[families]))

    def test_jpeg_branches_start_independently(self):
        import io
        from extract_features import image_crop
        image=Image.fromarray(np.random.default_rng(42).integers(0,256,(280,360,3),dtype=np.uint8))
        before=np.array(image).copy();views=crops(image)
        self.assertEqual(len(views),4)
        for v in views:self.assertEqual(v.size,(224,224))
        np.testing.assert_array_equal(np.asarray(views[0]),np.asarray(image_crop(image)))
        np.testing.assert_array_equal(np.asarray(views[3]),np.asarray(recompress(image_crop(image),50)))
        np.testing.assert_array_equal(np.asarray(image),before)
        buffer=io.BytesIO();image.save(buffer,format='JPEG',quality=75);buffer.seek(0)
        with Image.open(buffer) as default:
            np.testing.assert_array_equal(np.asarray(default.convert('RGB')),np.asarray(recompress(image,75)))

    def test_incomplete_or_wrong_split_rejected(self):
        with self.assertRaises(ValueError):validate_rows([],[])
        sources=['real','flux3','sdxl_turbo','z_image_turbo','mage_flow']
        rows=[dict(id=f'{s}/{i}',source=s,split='validation',target=int(s!='real'),reference_id=str(i),
                   content_group_id=str(i),sha256=str(i)) for s in sources for i in range(1500)]
        validate_rows(rows,rows)
        bad=[dict(r) for r in rows];bad[0]['split']='test'
        with self.assertRaises(ValueError):validate_rows(bad,rows)
        bad=[dict(r) for r in rows];bad[0]['target']=1
        with self.assertRaises(ValueError):validate_rows(bad,rows)


if __name__=='__main__':unittest.main()
