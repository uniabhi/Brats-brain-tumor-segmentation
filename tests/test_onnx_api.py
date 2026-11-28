import gzip
import importlib.util
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from app.api import app, cached_model
from onnx_inference import OnnxModel
from test_api import nifti

HAS_ONNX = all(importlib.util.find_spec(name) for name in ('onnx', 'onnxruntime'))
SHA256 = 'a' * 64


@unittest.skipUnless(HAS_ONNX, 'ONNX and ONNX Runtime are required for this test')
class OnnxApiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        cached_model.cache_clear()
        self.addCleanup(cached_model.cache_clear)
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.multiple('app.api', BACKEND='onnx', ONNX_DIR=self.folder))
        contexts.enter_context(patch('app.api.load_checkpoint', side_effect=AssertionError('PyTorch fallback')))
        self.client = contexts.enter_context(TestClient(app))
        self.shape = (12, 16, 2)
        self.affine = np.diag([2., 3., 4., 1.])
        self.files = {'flair': ('flair.nii', nifti(self.shape, affine=self.affine))}

    def make_graph(self, model_id='unet_flair', channels=1, digest=SHA256):
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        weights = numpy_helper.from_array(np.zeros((4, channels, 1, 1), np.float32), 'weights')
        bias = numpy_helper.from_array(np.array([0, 1, 2, 3], np.float32), 'bias')
        graph = helper.make_graph(
            [helper.make_node('Conv', ['image', 'weights', 'bias'], ['logits'])],
            'synthetic-segmentation',
            [helper.make_tensor_value_info('image', TensorProto.FLOAT, [1, channels, 128, 128])],
            [helper.make_tensor_value_info('logits', TensorProto.FLOAT, [1, 4, 128, 128])],
            [weights, bias],
        )
        export = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 18)], ir_version=10)
        helper.set_model_props(export, {'model_id': model_id, 'checkpoint_sha256': digest})
        path = self.folder / 'unet_flair.onnx'
        onnx.save(export, path)
        return path

    def test_onnx_slice_and_volume_provenance_and_label_mapping(self):
        self.make_graph()
        self.assertEqual(self.client.get('/health').json()['backend'], 'onnx')
        models = self.client.get('/models').json()
        self.assertEqual([item['id'] for item in models if item['available']], ['unet_flair'])

        data = {'model_id': 'unet_flair', 'slice_index': 0}
        response = self.client.post('/predict', data=data, files=self.files)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result['backend'], 'onnx')
        self.assertEqual(result['checkpoint_sha256'], SHA256)
        self.assertEqual(set(np.unique(result['mask'])), {3})

        response = self.client.post('/predict-volume', data=data, files=self.files)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['x-inference-backend'], 'onnx')
        self.assertEqual(response.headers['x-checkpoint-sha256'], SHA256)
        mask = nib.Nifti1Image.from_bytes(gzip.decompress(response.content))
        self.assertEqual(mask.shape, self.shape)
        np.testing.assert_array_equal(mask.affine, self.affine)
        self.assertEqual(set(np.unique(mask.dataobj)), {4})

    def test_missing_and_wrong_model_return_503(self):
        data = {'model_id': 'unet_flair', 'slice_index': 0}
        for generate in (False, True):
            if generate:
                self.make_graph(model_id='attunet_flair')
            response = self.client.post('/predict', data=data, files=self.files)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()['detail'], 'ONNX model unavailable or incompatible')

    def test_graph_contract_and_provenance_validation(self):
        with self.assertRaisesRegex(ValueError, 'FP32 slice contract'):
            OnnxModel(self.make_graph(channels=2), 'unet_flair')
        with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
            OnnxModel(self.make_graph(), 'unet_flair', expected_checkpoint_sha256='b' * 64)
        with self.assertRaisesRegex(ValueError, 'valid checkpoint SHA-256'):
            OnnxModel(self.make_graph(digest='missing'), 'unet_flair')
