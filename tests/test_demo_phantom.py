import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from scripts.generate_demo_mri import write_phantom


class DemoPhantomTests(unittest.TestCase):
    def test_aligned_inputs_and_brats_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'phantom'
            write_phantom(output)
            images = [
                nib.load(output / f'phantom-{name}.nii.gz')
                for name in ('flair', 't1ce', 'seg')
            ]
            for image in images:
                self.assertEqual(image.shape, (176, 192, 13))
                np.testing.assert_array_equal(image.affine, images[0].affine)
                self.assertEqual(image.header.get_xyzt_units()[0], 'mm')
            flair, t1ce, labels = [np.asarray(image.dataobj) for image in images]
            self.assertTrue(np.isfinite(flair).all() and np.isfinite(t1ce).all())
            self.assertFalse(np.array_equal(flair, t1ce))
            self.assertEqual(labels.dtype, np.dtype('uint8'))
            self.assertEqual(set(np.unique(labels)), {0, 1, 2, 4})
            with self.assertRaises(FileExistsError):
                write_phantom(output)
