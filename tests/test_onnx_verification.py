import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from onnx_verification import compare_logits, export_model, input_cases, verify_model


class ParityTests(unittest.TestCase):
    def setUp(self):
        self.logits = np.zeros((1, 4, 128, 128), np.float32)
        self.logits[:, 1] = 1

    def test_matching_logits_and_small_numeric_error(self):
        result = compare_logits(self.logits, self.logits + np.float32(1e-6))
        self.assertTrue(result['passed'])
        self.assertEqual(result['mask_disagreement_pixels'], 0)

    def test_mask_disagreement_fails_even_inside_logit_tolerance(self):
        self.logits[:, 2, 0, 0] = 1 - 1e-6
        actual = self.logits.copy()
        actual[:, 2, 0, 0] += 2e-6
        result = compare_logits(self.logits, actual)
        self.assertTrue(result['logits_close'])
        self.assertFalse(result['passed'])
        self.assertEqual(result['mask_disagreement_pixels'], 1)
        self.assertLess(result['changed_pixel_reference_margin_max'], 1e-5)

    def test_large_logit_error_fails_even_with_equal_masks(self):
        result = compare_logits(self.logits, self.logits + 0.01)
        self.assertFalse(result['passed'])
        self.assertEqual(result['mask_disagreement_pixels'], 0)

    def test_invalid_output(self):
        for actual in (self.logits[:, :3], self.logits.astype(np.float64), self.logits * np.nan):
            with self.assertRaises(ValueError):
                compare_logits(self.logits, actual)

    def test_case_generation_is_deterministic(self):
        for channels in (1, 2):
            first, second = input_cases(channels), input_cases(channels)
            self.assertEqual(set(first), {'zero', 'constant', 'random'})
            for name in first:
                self.assertEqual(tuple(first[name].shape), (1, channels, 128, 128))
                torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ('onnx', 'onnxruntime', 'onnxscript')),
                         'ONNX export/runtime dependencies not installed')
    def test_export_runtime_smoke_and_provenance(self):
        torch.set_num_threads(1)
        model = torch.nn.Conv2d(1, 4, 1).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'smoke.onnx'
            export_model(model, 'unet_flair', 'test-checkpoint', path)
            results = verify_model(model, path, input_cases(1), 'test-checkpoint')
            self.assertTrue(all(case['passed'] for case in results.values()))
            with self.assertRaises(ValueError):
                verify_model(model, path, input_cases(1), 'wrong-checkpoint')
            with self.assertRaises(FileExistsError):
                export_model(model, 'unet_flair', 'test-checkpoint', path)
