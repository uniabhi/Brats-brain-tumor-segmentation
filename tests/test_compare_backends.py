import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
if importlib.util.find_spec('onnxruntime'):
    from compare_backends import compare_volume_masks


@unittest.skipUnless(importlib.util.find_spec('onnxruntime'), 'ONNX Runtime is not installed')
class BackendComparisonTests(unittest.TestCase):
    def test_native_brats_labels_and_equal_scores_with_different_masks(self):
        target = np.array([[[4, 2, 0, 0]]], dtype=np.uint8)
        pytorch = np.array([[[4, 2, 4, 0]]], dtype=np.uint8)
        onnx = np.array([[[4, 2, 0, 4]]], dtype=np.uint8)

        quality = compare_volume_masks(pytorch, onnx, target)

        self.assertEqual(quality['pytorch'], quality['onnx'])
        self.assertAlmostEqual(quality['onnx']['ET']['dice'], 2 / 3, places=5)
        self.assertAlmostEqual(quality['onnx']['ET']['iou'], 1 / 2, places=5)
        self.assertEqual(quality['changed_voxels'], 2)
        self.assertEqual(quality['total_voxels'], 4)
