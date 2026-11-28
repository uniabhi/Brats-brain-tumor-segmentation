"""Full-volume preprocessing, slice coverage and NIfTI geometry regression tests."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import cv2
import nibabel as nib
import numpy as np
import torch

from verify_checkpoints import prepare_slice
from volume_inference import export_mask, load_inputs, predict_volume


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, tensor):
        assert not self.training and torch.is_inference_mode_enabled()
        self.inputs.append(tensor.clone())
        labels = torch.arange(128).view(1, 128).expand(128, 128) // 32
        return torch.nn.functional.one_hot(labels, 4).permute(2, 0, 1).unsqueeze(0).float()


class VolumeTests(unittest.TestCase):
    def test_original_preprocessing_all_slices_and_label_restoration(self):
        first = np.arange(7 * 11 * 3, dtype=np.float32).reshape(7, 11, 3)
        first[:, :, 1] = 0  # Must process empty/tumour-free slices too.
        for volumes in ([first], [first, first[::-1].copy()]):
            model = RecordingModel()
            mask, elapsed = predict_volume(model, volumes)
            self.assertEqual(len(model.inputs), 3)
            self.assertEqual(mask.shape, first.shape)
            self.assertEqual(mask.dtype, np.uint8)
            self.assertGreaterEqual(elapsed, 0)
            expected = np.tile(np.arange(128, dtype=np.uint8) // 32, (128, 1))
            expected = cv2.resize(expected, (11, 7), interpolation=cv2.INTER_NEAREST)
            expected[expected == 3] = 4
            for index, tensor in enumerate(model.inputs):
                torch.testing.assert_close(tensor, prepare_slice(volumes, index), rtol=0, atol=0)
                np.testing.assert_array_equal(mask[:, :, index], expected)

    def test_geometry_and_label_roundtrip(self):
        affine = np.array([[0, -2, 0, 20], [1.5, 0, 0, -10], [0, 0, -3, 42], [0, 0, 0, 1.]])
        reference = nib.Nifti1Image(np.ones((7, 11, 3)), affine)
        reference.set_qform(affine, 1)
        reference.set_sform(affine, 2)
        reference.header.set_xyzt_units('mm', 'sec')
        reference.header.set_slope_inter(2, 10)
        mask = np.resize(np.array([0, 1, 2, 4], np.uint8), reference.shape)
        with tempfile.TemporaryDirectory() as folder:
            for suffix in ('.nii', '.nii.gz'):
                path = Path(folder) / ('mask' + suffix)
                export_mask(mask, reference, path)
                actual = nib.load(path, mmap=False)
                np.testing.assert_array_equal(actual.get_fdata(), mask)
                np.testing.assert_allclose(actual.affine, reference.affine)
                self.assertEqual(actual.header.get_data_dtype(), np.dtype('uint8'))
                self.assertEqual(actual.header.get_zooms(), reference.header.get_zooms())
                self.assertEqual(actual.header.get_xyzt_units(), ('mm', 'sec'))
                for name in ('qform', 'sform'):
                    matrix, code = getattr(actual, 'get_' + name)(coded=True)
                    expected, expected_code = getattr(reference, 'get_' + name)(coded=True)
                    np.testing.assert_allclose(matrix, expected)
                    self.assertEqual(code, expected_code)
                with self.assertRaises(FileExistsError):
                    export_mask(mask, reference, path)

    def test_input_validation(self):
        good = np.ones((3, 4, 2), np.float32)
        for volumes in ([], [good] * 3, [good[:, :, 0]], [good, good[:1]], [good * np.nan]):
            with self.assertRaises(ValueError):
                predict_volume(RecordingModel(), volumes)
        with tempfile.TemporaryDirectory() as folder:
            flair, other = [Path(folder) / name for name in ('flair.nii', 'other.nii.gz')]
            nib.save(nib.Nifti1Image(good, np.eye(4)), flair)
            nib.save(nib.Nifti1Image(good, np.eye(4)), other)
            reference, volumes = load_inputs(flair, other)
            self.assertEqual(reference.shape, good.shape)
            self.assertEqual(len(volumes), 2)
            for array, affine in ((good[:1], np.eye(4)), (good, np.diag([2, 1, 1, 1])),
                                  (good * np.nan, np.eye(4)), (good[:, :, 0], np.eye(4))):
                nib.save(nib.Nifti1Image(array, affine), other)
                with self.assertRaises(ValueError):
                    load_inputs(flair, other)
            for mask in (good[:1], good * 3, good * np.nan):
                with self.assertRaises(ValueError):
                    export_mask(mask, reference, Path(folder) / 'mask.nii.gz')

    def test_invalid_logits(self):
        class BadModel(torch.nn.Module):
            def forward(self, tensor):
                return torch.full((1, 4, 128, 128), float('nan'))
        with self.assertRaises(ValueError):
            predict_volume(BadModel(), [np.zeros((3, 4, 2), np.float32)])


if __name__ == '__main__':
    unittest.main()
