"""Repeatable PyTorch CPU forward benchmark; never trains or exports private data."""

import argparse
import csv
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from config import CHECKPOINT_DIR, EXPERIMENTS
from verify_checkpoints import load_checkpoint, prepare_slice, verify
from volume_inference import load_inputs


def summarize_timings(timings):
    """Summarize batch-one milliseconds; throughput excludes all non-forward work."""
    values = np.asarray(timings, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Expected nonempty finite positive timings')
    return {
        'samples': int(values.size),
        'mean_ms': float(values.mean()),
        'median_ms': float(np.median(values)),
        'p95_ms': float(np.percentile(values, 95)),
        'forward_slices_per_second': float(1000 / values.mean()),
    }


def benchmark_model(model, volumes, channels, slices, warmup, repeats):
    """Reuse faithful preprocessing and the existing validated CPU timing loop."""
    if not slices or len(set(slices)) != len(slices):
        raise ValueError('Supply unique slice indices')
    if warmup < 1 or repeats < 1:
        raise ValueError('Warmup and repeats must be positive')
    # Prepare every input before collecting timings; do not time normalization.
    inputs = [(index, prepare_slice(volumes[:channels], index)) for index in slices]
    cases = {}
    timings = []
    model.cpu().eval()
    for index, tensor in inputs:
        result = verify(model, tensor, warmup=warmup, repeats=repeats)
        cases[str(index)] = result
        timings.extend(result['forward_ms'])
    return {'slices': cases, 'summary': summarize_timings(timings)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--flair', type=Path, required=True)
    parser.add_argument('--t1ce', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, default=Path(CHECKPOINT_DIR))
    parser.add_argument('--slices', type=int, nargs='+', default=[50, 66, 85, 113])
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args(argv)
    if min(args.threads, args.warmup, args.repeats) < 1:
        parser.error('Threads, warmup and repeats must be positive')
    if args.output_dir.exists():
        parser.error('Use a new output directory to preserve previous evidence')
    if len(set(args.slices)) != len(args.slices):
        parser.error('Slice indices must be unique')
    _, volumes = load_inputs(args.flair, args.t1ce)
    if any(index < 0 or index >= volumes[0].shape[2] for index in args.slices):
        parser.error('Slice index outside volume')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    report = {
        'completed': False, 'backend': 'pytorch_cpu_fp32',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
        'platform': platform.platform(), 'processor': platform.processor(),
        'threads': args.threads, 'interop_threads': 1, 'batch_size': 1,
        'warmup_per_slice': args.warmup, 'repeats_per_slice': args.repeats,
        'slice_indices': args.slices, 'volume_shape': list(volumes[0].shape),
        'scope': 'One local MRI case; model forward only; not end-to-end or population performance',
        'models': {}, 'errors': {},
    }
    args.output_dir.mkdir(parents=True)
    rows = []
    for model_id, spec in EXPERIMENTS.items():
        try:
            model, metadata = load_checkpoint(model_id, args.checkpoint_dir)
            result = benchmark_model(model, volumes, spec['in_channels'], args.slices,
                                     args.warmup, args.repeats)
            result.update(checkpoint_sha256=metadata['sha256'],
                          checkpoint_bytes=metadata['bytes'],
                          parameters=sum(p.numel() for p in model.parameters()))
            report['models'][model_id] = result
            rows.append({'model_id': model_id, **result['summary'],
                         'checkpoint_bytes': metadata['bytes'], 'parameters': result['parameters']})
            print(f"{model_id}: median {result['summary']['median_ms']:.2f} ms", flush=True)
            del model
        except Exception as exc:
            report['errors'][model_id] = f'{type(exc).__name__}: {exc}'
            print(f'FAIL {model_id}: {exc}', flush=True)
    report['completed'] = len(rows) == len(EXPERIMENTS) and not report['errors']
    (args.output_dir / 'benchmark.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if rows:
        with (args.output_dir / 'benchmark.csv').open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return 0 if report['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
