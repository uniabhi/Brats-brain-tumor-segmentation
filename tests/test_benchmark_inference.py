import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from benchmark_inference import benchmark_model, summarize_timings


class BenchmarkTests(unittest.TestCase):
    def test_statistics_and_throughput(self):
        result = summarize_timings([10, 20, 30, 40])
        self.assertEqual(result['samples'], 4)
        self.assertEqual(result['mean_ms'], 25)
        self.assertEqual(result['median_ms'], 25)
        self.assertAlmostEqual(result['p95_ms'], 38.5)
        self.assertEqual(result['forward_slices_per_second'], 40)

    def test_invalid_timings(self):
        for values in ([], [0], [-1], [float('nan')], [float('inf')], [[1, 2]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                summarize_timings(values)

    def test_excludes_warmup_and_runs_inference_mode(self):
        class Probe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, tensor):
                assert not self.training and torch.is_inference_mode_enabled()
                self.calls += 1
                return torch.zeros((1, 4, 128, 128))

        model = Probe()
        volumes = [np.ones((4, 4, 2), dtype=np.float32)]
        with patch('verify_checkpoints.time.perf_counter', side_effect=[0, .01, 1, 1.02, 2, 2.03, 3, 3.04]):
            result = benchmark_model(model, volumes, 1, [0, 1], 3, 2)
        self.assertEqual(model.calls, 10)
        self.assertEqual(result['summary']['samples'], 4)
        self.assertAlmostEqual(result['summary']['mean_ms'], 25)

    def test_invalid_slice_selection(self):
        volumes = [np.ones((4, 4, 2), dtype=np.float32)]
        for slices in ([], [0, 0], [-1], [2]):
            with self.subTest(slices=slices), self.assertRaises(ValueError):
                benchmark_model(torch.nn.Identity(), volumes, 1, slices, 1, 1)


if __name__ == '__main__':
    unittest.main()
