"""Download integration tests using all four real checkpoints and small volumes."""
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from app.api import app, LOCK
from config import EXPERIMENTS
from test_api import nifti


class VolumeApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.reference = nib.Nifti1Image(np.zeros((9, 13, 2), np.float32),
                                      np.diag([-2., 3., 4., 1.]))
        cls.reference.set_qform(cls.reference.affine, 1)
        cls.reference.set_sform(cls.reference.affine, 2)
        cls.reference.header.set_xyzt_units('mm')
        cls.content = cls.reference.to_bytes()

    def request(self, model='unet_flair', **files):
        items = {'flair': ('flair.nii', self.content)}
        items.update(files)
        return self.client.post('/predict-volume', data={'model_id': model}, files=items)

    def test_all_models_download_geometry_and_labels(self):
        for model_id in EXPERIMENTS:
            with self.subTest(model=model_id):
                response = self.request(model_id, t1ce=('t1ce.nii.gz', gzip.compress(self.content)))
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers['content-type'], 'application/gzip')
                self.assertIn(model_id + '_mask.nii.gz', response.headers['content-disposition'])
                self.assertEqual(response.headers['cache-control'], 'no-store')
                self.assertEqual(response.headers['x-label-convention'], 'BraTS:0,1,2,4')
                self.assertEqual(response.headers['x-slices-processed'], '2')
                self.assertEqual(len(response.headers['x-checkpoint-sha256']), 64)
                self.assertGreater(float(response.headers['x-forward-ms']), 0)
                self.assertGreaterEqual(float(response.headers['x-processing-ms']),
                                        float(response.headers['x-forward-ms']))
                image = nib.Nifti1Image.from_bytes(gzip.decompress(response.content))
                self.assertEqual(image.shape, self.reference.shape)
                np.testing.assert_allclose(image.affine, self.reference.affine)
                self.assertEqual(image.header.get_xyzt_units(), self.reference.header.get_xyzt_units())
                self.assertEqual(image.get_data_dtype(), np.dtype('uint8'))
                self.assertTrue(set(np.unique(image.get_fdata())) <= {0, 1, 2, 4})
                for name in ('qform', 'sform'):
                    matrix, code = getattr(image, 'get_' + name)(coded=True)
                    expected, expected_code = getattr(self.reference, 'get_' + name)(coded=True)
                    np.testing.assert_allclose(matrix, expected)
                    self.assertEqual(code, expected_code)

    def test_bad_requests_and_limits(self):
        for model in ('unknown', 'unet_flair_t1ce'):
            self.assertEqual(self.request(model).status_code, 422)
        for name, content, code in [('bad.nii', b'bad', 422), ('empty.nii', b'', 413),
                                     ('bad.txt', self.content, 422),
                                     ('nan.nii', nifti(values=np.full((2, 2, 2), np.nan, np.float32)), 422),
                                     ('4d.nii', nifti((2, 2, 2, 2)), 422)]:
            self.assertEqual(self.request(flair=(name, content)).status_code, code)
        self.assertEqual(self.request(t1ce=('wrong.nii', nifti())).status_code, 422)
        shifted = self.reference.affine.copy()
        shifted[0, 3] += 10
        self.assertEqual(self.request(t1ce=('wrong.nii', nifti((9, 13, 2), shifted))).status_code, 422)
        with patch('app.api.MAX_FILE', 100):
            self.assertEqual(self.request().status_code, 413)
        with patch('app.api.MAX_EXPANDED', 100):
            self.assertEqual(self.request(flair=('f.nii.gz', gzip.compress(self.content))).status_code, 413)

    def test_service_errors_and_busy(self):
        with patch('app.api.cached_model', side_effect=FileNotFoundError()):
            self.assertEqual(self.request().status_code, 503)
        with patch('app.api.predict_volume', side_effect=ValueError('private detail')):
            response = self.request()
            self.assertEqual(response.status_code, 500)
            self.assertNotIn('private detail', response.text)
        with LOCK:
            self.assertEqual(self.request().status_code, 409)
        self.assertFalse(LOCK.locked())

    def test_temp_cleanup_on_success_and_export_failure(self):
        original = tempfile.TemporaryDirectory
        folders = []
        def tracked(*args, **kwargs):
            directory = original(*args, **kwargs)
            folders.append(Path(directory.name))
            return directory
        with patch('app.api.tempfile.TemporaryDirectory', side_effect=tracked):
            self.assertEqual(self.request().status_code, 200)
            with patch('app.api.export_mask', side_effect=OSError('export failed')):
                self.assertEqual(self.request().status_code, 500)
        self.assertGreaterEqual(len(folders), 4)
        self.assertTrue(all(not folder.exists() for folder in folders))
        self.assertFalse(LOCK.locked())

    def test_demo_missing_and_valid_fixture(self):
        with tempfile.TemporaryDirectory() as folder, patch('app.api.ROOT', Path(folder)):
            self.assertEqual(self.client.post('/demo-volume', data={'model_id': 'unknown'}).status_code, 422)
            self.assertEqual(self.client.post('/demo-volume').status_code, 404)
            sample = Path(folder) / 'data/phase0_sample'
            sample.mkdir(parents=True)
            (sample / 'flair.nii').write_bytes(self.content)
            response = self.client.post('/demo-volume', data={'model_id': 'unet_flair'})
            self.assertEqual(response.status_code, 200)


if __name__ == '__main__':
    unittest.main()
