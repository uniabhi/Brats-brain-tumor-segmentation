"""Export existing CPU checkpoints to fixed-shape FP32 ONNX and check parity."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from config import CHECKPOINT_DIR, EXPERIMENTS, IMAGE_SIZE, NUM_CLASSES
from verify_checkpoints import load_checkpoint, prepare_slice
from volume_inference import load_inputs

# Chosen before running comparisons. Any mask disagreement fails acceptance.
ATOL = 1e-4
RTOL = 1e-4
OPSET = 18


def compare_logits(reference, actual):
    """Compare finite FP32 NCHW logits and argmax masks, retaining tie diagnostics."""
    reference, actual = np.asarray(reference), np.asarray(actual)
    expected = (1, NUM_CLASSES, IMAGE_SIZE, IMAGE_SIZE)
    if reference.shape != expected or actual.shape != expected:
        raise ValueError(f'Expected logits shape {expected}')
    if reference.dtype != np.float32 or actual.dtype != np.float32:
        raise ValueError('Expected FP32 logits')
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError('Non-finite logits')
    error = np.abs(reference.astype(np.float64) - actual.astype(np.float64))
    close = error <= ATOL + RTOL * np.abs(reference.astype(np.float64))
    changed = reference.argmax(1) != actual.argmax(1)
    margins = np.sort(reference, axis=1)
    changed_margins = (margins[:, -1] - margins[:, -2])[changed]
    return {
        'passed': bool(close.all() and not changed.any()),
        'logits_close': bool(close.all()),
        'max_abs_error': float(error.max()),
        'mean_abs_error': float(error.mean()),
        'logits_outside_tolerance': int((~close).sum()),
        'mask_disagreement_pixels': int(changed.sum()),
        'mask_agreement_fraction': float(1 - changed.mean()),
        'changed_pixel_reference_margin_min': float(changed_margins.min()) if changed.any() else None,
        'changed_pixel_reference_margin_max': float(changed_margins.max()) if changed.any() else None,
    }


def export_model(model, model_id, checkpoint_sha256, destination):
    """Export without altering architecture/weights; publish only a checked graph."""
    import onnx

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Refusing to overwrite {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    channels = EXPERIMENTS[model_id]['in_channels']
    model.cpu().eval()
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='onnx-export-') as folder:
        staged = Path(folder) / 'model.onnx'
        with torch.inference_mode():
            torch.onnx.export(model, (torch.zeros(1, channels, IMAGE_SIZE, IMAGE_SIZE),),
                              str(staged), input_names=['image'], output_names=['logits'],
                              opset_version=OPSET, dynamo=True, external_data=False)
        graph = onnx.load(str(staged))
        onnx.helper.set_model_props(graph, {
            'model_id': model_id, 'checkpoint_sha256': checkpoint_sha256,
            'input_contract': 'float32 NCHW; batch=1; spatial=128x128; FLAIR then optional T1ce',
            'output_contract': 'raw FP32 logits; internal labels 0,1,2,3; map 3 to BraTS 4',
        })
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, str(staged))
        # Copy with exclusive creation, keeping any existing output untouched.
        with staged.open('rb') as source, destination.open('xb') as target:
            import shutil
            shutil.copyfileobj(source, target)
    return destination


def verify_model(model, path, cases, checkpoint_sha256, threads=1):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    if session.get_modelmeta().custom_metadata_map.get('checkpoint_sha256') != checkpoint_sha256:
        raise ValueError('ONNX/checkpoint provenance mismatch')
    results = {}
    with torch.inference_mode():
        for name, tensor in cases.items():
            reference = model(tensor).numpy()
            actual = session.run(['logits'], {'image': tensor.numpy()})[0]
            results[name] = compare_logits(reference, actual)
    return results


def input_cases(channels, volumes=None, slices=()):
    """Representative local MRI plus deterministic zero/constant/random edge cases."""
    shape = (1, channels, IMAGE_SIZE, IMAGE_SIZE)
    rng = np.random.default_rng(42)
    cases = {'zero': torch.zeros(shape), 'constant': torch.ones(shape),
             'random': torch.from_numpy(rng.standard_normal(shape).astype(np.float32))}
    if volumes is not None:
        for index in slices:
            cases[f'mri_slice_{index}'] = prepare_slice(volumes[:channels], index)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, default=Path(CHECKPOINT_DIR))
    parser.add_argument('--flair', type=Path)
    parser.add_argument('--t1ce', type=Path)
    parser.add_argument('--slices', type=int, nargs='+', default=[50, 66, 85, 113])
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if bool(args.flair) != bool(args.t1ce):
        parser.error('Supply both FLAIR and T1ce to verify all four models on MRI')
    if args.threads < 1:
        parser.error('Threads must be positive')
    if args.output_dir.exists():
        parser.error('Use a new output directory to preserve earlier artifacts and reports')
    torch.set_num_threads(args.threads)
    volumes = load_inputs(args.flair, args.t1ce)[1] if args.flair else None
    if volumes is not None and any(not 0 <= z < volumes[0].shape[2] for z in args.slices):
        parser.error('MRI slice index outside volume')
    report = {'passed': False, 'atol': ATOL, 'rtol': RTOL, 'required_mask_agreement': 1.0,
              'opset': OPSET, 'fixed_batch': 1, 'fixed_spatial': [128, 128],
              'threads': args.threads, 'python': sys.version, 'platform': platform.platform(),
              'input_scope': 'local MRI plus synthetic' if volumes is not None else 'synthetic only',
              'versions': {'torch': torch.__version__, 'numpy': np.__version__},
              'models': {}, 'errors': {}}
    args.output_dir.mkdir(parents=True)
    try:
        for package in ('onnx', 'onnxruntime', 'onnxscript'):
            report['versions'][package] = importlib.metadata.version(package)
        for model_id, spec in EXPERIMENTS.items():
            try:
                model, metadata = load_checkpoint(model_id, args.checkpoint_dir)
                path = export_model(model, model_id, metadata['sha256'], args.output_dir / f'{model_id}.onnx')
                cases = input_cases(spec['in_channels'], volumes, args.slices)
                results = verify_model(model, path, cases, metadata['sha256'], args.threads)
                report['models'][model_id] = {
                    'checkpoint_sha256': metadata['sha256'], 'onnx_bytes': path.stat().st_size,
                    'onnx_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'cases': results, 'passed': all(case['passed'] for case in results.values())}
                print(f"{model_id}: {'PASS' if report['models'][model_id]['passed'] else 'FAIL'}", flush=True)
            except Exception as exc:
                report['errors'][model_id] = f'{type(exc).__name__}: {exc}'
                print(f'FAIL {model_id}: {exc}', flush=True)
        report['passed'] = (not report['errors'] and len(report['models']) == 4
                            and all(item['passed'] for item in report['models'].values()))
    except importlib.metadata.PackageNotFoundError as exc:
        report['errors']['dependencies'] = str(exc)
        print('Missing dependencies. Install onnx, onnxruntime and onnxscript in this environment.')
    finally:
        (args.output_dir / 'parity.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
