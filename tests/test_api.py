import gzip
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient
from app.api import app, decode_volume
from config import EXPERIMENTS


def nifti(shape=(20, 24, 3), affine=None, values=None):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'volume.nii'
        array = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) if values is None else values
        nib.save(nib.Nifti1Image(array, np.eye(4) if affine is None else affine), path)
        return path.read_bytes()


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.content = nifti()

    def request(self, model='unet_flair', index=1, **extra):
        files = {'flair': ('flair.nii', self.content, 'application/octet-stream')}
        files.update(extra)
        return self.client.post('/predict', data={'model_id': model, 'slice_index': index}, files=files)

    def test_health_models_and_home(self):
        self.assertEqual(self.client.get('/health').json()['status'], 'ok')
        self.assertEqual(len(self.client.get('/models').json()), 4)
        self.assertIn('Make the invisible', self.client.get('/').text)

    def test_all_four_real_models_via_api(self):
        for model in EXPERIMENTS:
            with self.subTest(model=model):
                response = self.request(model, t1ce=('t1ce.nii.gz', gzip.compress(self.content)))
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(np.shape(result['mask']), (128, 128))
                self.assertTrue(set(np.unique(result['mask'])) <= {0, 1, 2, 3})
                self.assertIsNone(result['metrics'])
                self.assertGreater(result['forward_ms'], 0)

    def test_ground_truth_metrics(self):
        response = self.request(segmentation=('seg.nii', nifti(values=np.zeros((20, 24, 3), np.float32))))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()['metrics']), {'WT', 'TC', 'ET'})

    def test_invalid_selection_slice_and_missing_modality(self):
        for model, index in [('unknown', 1), ('unet_flair_t1ce', 1), ('unet_flair', -1), ('unet_flair', 3)]:
            with self.subTest(model=model, index=index):
                self.assertEqual(self.request(model, index).status_code, 422)

    def test_invalid_files(self):
        for name, data, expected in [('bad.txt', self.content, 422), ('bad.nii', b'bad', 422),
                                     ('empty.nii', b'', 413), ('bad.nii.gz', b'bad', 422),
                                     ('nan.nii', nifti(values=np.full((2, 2, 2), np.nan, np.float32)), 422),
                                     ('four.nii', nifti((2, 2, 2, 2)), 422)]:
            with self.subTest(name=name):
                self.assertEqual(self.request(flair=(name, data)).status_code, expected)

    def test_geometry_and_label_rejection(self):
        shifted = np.eye(4)
        shifted[0, 3] = 5
        for extra in [{'t1ce': ('t.nii', nifti(affine=shifted))},
                      {'t1ce': ('t.nii', nifti((10, 12, 3)))},
                      {'segmentation': ('s.nii', nifti())}]:
            self.assertEqual(self.request(**extra).status_code, 422)

    def test_size_and_expansion_limits(self):
        with patch('app.api.MAX_FILE', 100):
            self.assertEqual(self.request().status_code, 413)
        with patch('app.api.MAX_EXPANDED', 100):
            self.assertEqual(self.request(flair=('f.nii.gz', gzip.compress(self.content))).status_code, 413)

    def test_missing_checkpoint_is_service_error(self):
        with patch('app.api.cached_model', side_effect=FileNotFoundError()):
            self.assertEqual(self.request().status_code, 503)
