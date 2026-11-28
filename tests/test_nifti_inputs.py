"""NIfTI input contract tests using temporary synthetic volumes."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import nibabel as nib
import numpy as np
from verify_checkpoints import read_volumes, prepare_slice


class NiftiTests(unittest.TestCase):
    def test_aligned_pair_and_geometry_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ('flair.nii', 't1ce.nii.gz')]
            data = np.ones((8, 10, 3), dtype=np.float32)
            affine = np.diag([1., 2., 3., 1.])
            for path in paths:
                nib.save(nib.Nifti1Image(data, affine), path)
            volumes = read_volumes(*paths)
            self.assertEqual(tuple(prepare_slice(volumes, 1).shape), (1, 2, 128, 128))
            np.testing.assert_array_equal(volumes[0], data)
            shifted = affine.copy()
            shifted[0, 3] = 10
            nib.save(nib.Nifti1Image(data, shifted), paths[1])
            with self.assertRaises(ValueError):
                read_volumes(*paths)
            nib.save(nib.Nifti1Image(data[:4], affine), paths[1])
            with self.assertRaises(ValueError):
                read_volumes(*paths)

    def test_malformed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'bad.nii'
            path.write_bytes(b'not a nifti')
            with self.assertRaises(nib.filebasedimages.ImageFileError):
                read_volumes(path, path)
