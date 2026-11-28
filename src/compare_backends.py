"""Compare CPU forward latency and full-volume segmentation on one labeled MRI."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from benchmark_inference import summarize_timings
from config import CHECKPOINT_DIR, EXPERIMENTS
from metrics import compute_subregion_metrics
from onnx_verification import compare_logits
from preprocessing import remap_labels
from verify_checkpoints import load_checkpoint, prepare_slice
from volume_inference import load_inputs, predict_volume


class OnnxModel(torch.nn.Module):
    """Adapt ONNX Runtime to the shared volume inference interface."""

    def __init__(self, path, threads, checkpoint_sha256):
        super().__init__()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=['CPUExecutionProvider']
        )
        if self.session.get_modelmeta().custom_metadata_map.get('checkpoint_sha256') != checkpoint_sha256:
            raise ValueError('ONNX/checkpoint provenance mismatch')

    def run(self, array):
        return self.session.run(['logits'], {'image': array})[0]

    def forward(self, tensor):
        return torch.from_numpy(self.run(tensor.numpy()))


@torch.inference_mode()
def benchmark_pair(pytorch, onnx, inputs, warmup, repeats):
    backends = ('pytorch', 'onnx')
    timings = {name: [] for name in backends}
    parity = {}
    for index, tensor in inputs.items():
        array = tensor.numpy()

        def run_pytorch():
            return pytorch(tensor)

        def run_onnx():
            return onnx.run(array)

        runners = dict(zip(backends, (run_pytorch, run_onnx)))
        for _ in range(warmup):
            run_pytorch()
            run_onnx()
        for repeat in range(repeats):
            order = backends if (len(parity) * repeats + repeat) % 2 == 0 else backends[::-1]
            for name in order:
                start = time.perf_counter()
                result = runners[name]()
                timings[name].append((time.perf_counter() - start) * 1000)
                del result
        parity[index] = compare_logits(run_pytorch().numpy(), run_onnx())
    return timings, parity


def compare_volume_masks(pytorch, onnx, ground_truth):
    """Score both native-grid BraTS masks with the project's region definitions."""
    target = remap_labels(ground_truth)
    quality = {}
    for name, mask in (('pytorch', pytorch), ('onnx', onnx)):
        scores = compute_subregion_metrics(remap_labels(mask), target)
        quality[name] = {
            region: {metric: float(values[metric]) for metric in ('dice', 'iou')}
            for region, values in scores.items()
        }
    quality['changed_voxels'] = int(np.count_nonzero(pytorch != onnx))
    quality['total_voxels'] = int(target.size)
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('flair', 't1ce', 'segmentation', 'onnx-dir', 'output'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, default=Path(CHECKPOINT_DIR))
    parser.add_argument('--slices', type=int, nargs='+', default=[50, 66, 85, 113])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output path to preserve previous results')
    if min(args.threads, args.warmup, args.repeats) < 1:
        parser.error('Threads, warm-up and repeats must be positive')
    _, volumes = load_inputs(args.flair, args.t1ce)
    # Validate the segmentation against the FLAIR grid before running either backend.
    _, (_, target) = load_inputs(args.flair, args.segmentation)
    if not np.isin(target, [0, 1, 2, 4]).all():
        parser.error('Ground truth must use BraTS labels 0, 1, 2, 4')
    if len(set(args.slices)) != len(args.slices) or any(
        not 0 <= index < target.shape[2] for index in args.slices
    ):
        parser.error('Slice indices must be distinct and inside the volume')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    report = {
        'platform': platform.platform(),
        'processor': platform.processor(),
        'versions': {'torch': torch.__version__, 'onnxruntime': ort.__version__, 'numpy': np.__version__},
        'threads': args.threads,
        'interop_threads': 1,
        'batch_size': 1,
        'warmup_per_slice': args.warmup,
        'repeats_per_slice': args.repeats,
        'timed_slices': args.slices,
        'volume_shape': list(target.shape),
        'models': {},
    }
    inputs = {
        channels: {index: prepare_slice(volumes[:channels], index) for index in args.slices}
        for channels in sorted({spec['in_channels'] for spec in EXPERIMENTS.values()})
    }
    for model_id, spec in EXPERIMENTS.items():
        pytorch, metadata = load_checkpoint(model_id, args.checkpoint_dir)
        path = args.onnx_dir / f'{model_id}.onnx'
        onnx = OnnxModel(path, args.threads, metadata['sha256'])
        timings, parity = benchmark_pair(pytorch, onnx, inputs[spec['in_channels']], args.warmup, args.repeats)
        pytorch_mask, _ = predict_volume(pytorch, volumes[:spec['in_channels']])
        onnx_mask, _ = predict_volume(onnx, volumes[:spec['in_channels']])
        quality = compare_volume_masks(pytorch_mask, onnx_mask, target)
        summary = {name: summarize_timings(samples) for name, samples in timings.items()}
        report['models'][model_id] = {
            'checkpoint_sha256': metadata['sha256'],
            'onnx_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'onnx_bytes': path.stat().st_size,
            'raw_ms': timings,
            'timing': summary,
            'timed_slice_parity': parity,
            'volume_quality': quality,
            'passed': all(case['passed'] for case in parity.values()) and quality['changed_voxels'] == 0,
        }
        print(
            f"{model_id}: PyTorch {summary['pytorch']['median_ms']:.2f} ms, "
            f"ONNX {summary['onnx']['median_ms']:.2f} ms, {quality['changed_voxels']} changed voxels",
            flush=True,
        )
    report['passed'] = all(model['passed'] for model in report['models'].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
