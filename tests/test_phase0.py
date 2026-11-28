"""Phase 0 contract tests; real checkpoints are explicitly optional fixtures."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import torch

from config import CHECKPOINT_DIR, EXPERIMENTS
from preprocessing import remap_labels, z_score_normalise
from verify_checkpoints import load_checkpoint, prepare_slice, verify


class PreprocessingTests(unittest.TestCase):
    def test_positive_voxel_normalization(self):
        volume = np.array([0, -5, 1, 3], dtype=np.float32)
        np.testing.assert_array_equal(z_score_normalise(volume), [0, 0, -1, 1])

    def test_original_empty_and_constant_behavior(self):
        for volume in (np.zeros((2, 2, 2)), np.ones((2, 2, 2))):
            np.testing.assert_array_equal(z_score_normalise(volume), np.zeros_like(volume))
        # Original code returns unchanged float32 values when no voxel is positive.
        np.testing.assert_array_equal(z_score_normalise(np.array([-2, 0])), [-2, 0])

    def test_labels(self):
        np.testing.assert_array_equal(remap_labels(np.array([0, 1, 2, 4])), [0, 1, 2, 3])

    def test_volume_not_slice_normalization_and_channel_order(self):
        first = np.arange(1, 25, dtype=np.float32).reshape(3, 4, 2)
        second = first[::-1].copy()
        output = prepare_slice([first, second], 1)
        self.assertEqual(tuple(output.shape), (1, 2, 128, 128))
        self.assertEqual(output.dtype, torch.float32)
        for channel, volume in enumerate((first, second)):
            expected = cv2.resize(((volume-volume.mean())/volume.std())[:, :, 1],
                                  (128, 128), interpolation=cv2.INTER_LINEAR)
            np.testing.assert_allclose(output[0, channel].numpy(), expected, atol=1e-6)
        self.assertTrue(torch.equal(output, prepare_slice([first, second], 1)))

    def test_no_tumour_filter_and_single_channel(self):
        output = prepare_slice([np.zeros((20, 30, 2), dtype=np.float32)], 0)
        self.assertEqual(tuple(output.shape), (1, 1, 128, 128))
        self.assertEqual(output.count_nonzero(), 0)

    def test_invalid_inputs(self):
        good = np.ones((2, 3, 4), dtype=np.float32)
        for volumes, index in [([], 0), ([good]*3, 0), ([good], -1), ([good], 4),
                               ([good[:, :, 0]], 0), ([good, good[:1]], 0),
                               ([good*np.nan], 0)]:
            with self.subTest(index=index, count=len(volumes)), self.assertRaises(ValueError):
                prepare_slice(volumes, index)


class CheckpointTests(unittest.TestCase):
    def test_all_available_checkpoints(self):
        torch.set_num_threads(1)
        for model_id, spec in EXPERIMENTS.items():
            with self.subTest(model=model_id):
                path = Path(CHECKPOINT_DIR) / f"{model_id}_best.pth"
                if not path.exists():
                    self.skipTest(f"Checkpoint fixture missing: {path.name}")
                model, metadata = load_checkpoint(model_id)
                self.assertFalse(model.training)
                self.assertEqual(next(model.parameters()).device.type, "cpu")
                self.assertEqual(len(metadata["sha256"]), 64)
                result = verify(model, torch.zeros(1, spec["in_channels"], 128, 128), 1, 1)
                self.assertTrue(result["finite_logits"])
                # Strict loading must reject an incompatible channel configuration.
                wrong = type(model)(in_channels=3, num_classes=4, base_filters=32)
                with self.assertRaises(RuntimeError):
                    wrong.load_state_dict(model.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
