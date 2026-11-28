"""Evaluate matching CPU backends on local historical BraTS test cases."""

import argparse
import csv
import hashlib
import json
import platform
import random
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath
from statistics import mean, median
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
import torch
from filelock import FileLock, Timeout

from compare_backends import compare_volume_masks
from config import CHECKPOINT_DIR, EXPERIMENTS, IMAGE_SIZE
from onnx_inference import OnnxModel
from verify_checkpoints import load_checkpoint
from volume_inference import load_inputs, predict_volume

REGIONS = ('WT', 'TC', 'ET')
MODALITIES = ('flair', 't1ce', 'seg')
BACKENDS = ('pytorch', 'onnx')


def select_cases(results_dir, count, seed):
    """Sample from complete records shared by all four historical test tables."""
    membership = []
    phase0_case = None
    for model_id in EXPERIMENTS:
        with (results_dir / f'{model_id}_patient_results.csv').open(
            newline='', encoding='utf-8-sig'
        ) as handle:
            regions_by_case = {}
            for row in csv.DictReader(handle):
                case_id = row['patient_id']
                regions_by_case.setdefault(case_id, set()).add(row['region'])
        if model_id == 'unet_flair':
            # Implementation status records the first row as the Phase 0 source.
            phase0_case = next(iter(regions_by_case), None)
        membership.append({
            case_id for case_id, regions in regions_by_case.items()
            if case_id and regions == set(REGIONS)
        })
    shared = set.intersection(*membership)
    eligible = sorted(shared - {phase0_case})
    if not 1 <= count <= len(eligible):
        raise ValueError(f'Requested {count} cases, but {len(eligible)} are eligible')
    return random.Random(seed).sample(eligible, count), {
        'test_cases_by_model': dict(zip(EXPERIMENTS, map(len, membership))),
        'shared_test_cases': len(shared),
        'prior_smoke_case_excluded': phase0_case in shared,
        'eligible_cases': len(eligible),
        'selection_seed': seed,
    }


def index_members(archive, cases):
    """Resolve one volume per role using exact basenames and reject ambiguity."""
    expected = {
        f'{case_id}_{role}{extension}': (case_id, role)
        for case_id in cases for role in MODALITIES for extension in ('.nii', '.nii.gz')
    }
    members = {case_id: {} for case_id in cases}
    for entry in archive.infolist():
        key = expected.get(PurePosixPath(entry.filename).name)
        if key is None or entry.is_dir():
            continue
        case_id, role = key
        if role in members[case_id]:
            raise ValueError(f'Multiple archive matches for {case_id} {role}')
        members[case_id][role] = entry
    for case_id, files in members.items():
        if set(files) != set(MODALITIES):
            raise ValueError(f'Incomplete archive files for {case_id}')
    return members


def read_case(archive, members, work_dir):
    """Extract the chosen members into temporary filenames, then validate geometry."""
    paths = {}
    with tempfile.TemporaryDirectory(dir=work_dir, prefix='case-input-') as folder:
        for role, entry in members.items():
            extension = '.nii.gz' if entry.filename.endswith('.nii.gz') else '.nii'
            path = Path(folder) / f'{role}{extension}'
            with archive.open(entry) as source, path.open('xb') as destination:
                shutil.copyfileobj(source, destination)
            paths[role] = path
        _, volumes = load_inputs(paths['flair'], paths['t1ce'])
        _, (_, target) = load_inputs(paths['flair'], paths['seg'])
    if not np.isin(target, (0, 1, 2, 4)).all():
        raise ValueError('Ground truth must use BraTS labels 0, 1, 2, 4')
    return volumes, target.astype(np.uint8)


def measure_pair(models, volumes, target, order):
    masks, timings = {}, {}
    for backend in order:
        start = time.perf_counter()
        masks[backend], forward_ms = predict_volume(models[backend], volumes)
        timings[backend] = {
            'processing_ms': (time.perf_counter() - start) * 1000,
            'forward_ms': forward_ms,
        }
    return {'quality': compare_volume_masks(masks['pytorch'], masks['onnx'], target),
            'timings': timings}


def summarize(records):
    summaries = {}
    for model_id in EXPERIMENTS:
        group = [record for record in records if record['model_id'] == model_id]
        summary = {'cases': len(group)}
        for backend in BACKENDS:
            summary[backend] = {
                'mean_scores': {
                    region: {
                        metric: mean(item['quality'][backend][region][metric] for item in group)
                        for metric in ('dice', 'iou')
                    }
                    for region in REGIONS
                },
                'median_processing_ms': median(item['timings'][backend]['processing_ms'] for item in group),
                'median_forward_ms': median(item['timings'][backend]['forward_ms'] for item in group),
            }
        changed = [item['quality']['changed_voxels'] for item in group]
        summary['exact_cases'] = sum(count == 0 for count in changed)
        summary['changed_voxels'] = sum(changed)
        summary['total_voxels'] = sum(item['quality']['total_voxels'] for item in group)
        summaries[model_id] = summary
    return summaries


def write_json(path, payload):
    """Publish a JSON file after it has been written and closed."""
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=path.parent, prefix='.pending-',
            delete=False,
        ) as handle:
            staged = Path(handle.name)
            json.dump(payload, handle, indent=2, allow_nan=False)
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def restore_progress(journal, schedule):
    """Recover the completed prefix in order and reject out-of-plan entries."""
    records = []
    for index, path in enumerate(sorted(journal.glob('*.json'))):
        if index >= len(schedule) or path.name != f'{index + 1:04d}.json':
            raise ValueError('The progress journal is missing a pair or contains an unexpected entry')
        record = json.loads(path.read_text(encoding='utf-8'))
        if (record.get('case_id'), record.get('model_id')) != schedule[index]:
            raise ValueError('A saved pair does not match the recorded cohort order')
        records.append(record)
    return records


def start_or_resume(output_dir, plan, resume):
    manifest = output_dir / 'cohort.json'
    if resume:
        if not manifest.is_file() or json.loads(manifest.read_text(encoding='utf-8')) != plan:
            raise ValueError('Resume requires the same cohort, input artifacts and evaluation settings')
    else:
        write_json(manifest, plan)
    journal = output_dir / 'pairs'
    journal.mkdir(exist_ok=True)
    return journal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('archive', 'results-dir', 'onnx-dir', 'output-dir'):
        parser.add_argument(f'--{option}', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, default=Path(CHECKPOINT_DIR))
    parser.add_argument('--cases', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--resume', action='store_true', help='Continue an existing run using its original settings')
    parser.add_argument('--max-pairs', type=int, help='Pause after this many new model–case pairs')
    args = parser.parse_args()
    if args.resume and not args.output_dir.is_dir():
        parser.error('Resume requires an existing output directory')
    if not args.resume and args.output_dir.exists():
        parser.error('Choose a new output directory')
    if min(args.threads, args.cases) < 1 or (args.max_pairs is not None and args.max_pairs < 1):
        parser.error('Case, thread and pair counts must be positive')
    cases, selection = select_cases(args.results_dir, args.cases, args.seed)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    try:
        evaluate(args, cases, selection)
    except (Timeout, ValueError) as exc:
        parser.exit(1, f'Evaluation stopped: {exc}\n')
    return 0


def evaluate(args, cases, selection):
    schedule = [(case_id, model_id) for case_id in cases for model_id in EXPERIMENTS]
    with ZipFile(args.archive) as archive:
        members = index_members(archive, cases)
        archive_signature = [
            (entry.filename, entry.CRC, entry.file_size)
            for files in members.values() for _, entry in sorted(files.items())
        ]
        models = {}
        checkpoint_hashes, onnx_hashes = {}, {}
        for model_id, spec in EXPERIMENTS.items():
            pytorch, metadata = load_checkpoint(model_id, args.checkpoint_dir)
            onnx_path = args.onnx_dir / f'{model_id}.onnx'
            onnx = OnnxModel(onnx_path, model_id,
                             threads=args.threads, expected_checkpoint_sha256=metadata['sha256'])
            models[model_id] = {'pytorch': pytorch, 'onnx': onnx.eval()}
            checkpoint_hashes[model_id] = metadata['sha256']
            onnx_hashes[model_id] = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            with torch.inference_mode():
                warm = torch.zeros(1, spec['in_channels'], IMAGE_SIZE, IMAGE_SIZE)
                pytorch(warm)
                onnx(warm)

        plan = {**selection, 'report_version': 2, 'case_count': len(cases), 'threads': args.threads,
                'platform': platform.platform(), 'processor': platform.processor(),
                'python': platform.python_version(), 'numpy': np.__version__,
                'torch': str(torch.__version__), 'onnxruntime': ort.__version__,
                'checkpoint_sha256': checkpoint_hashes, 'onnx_sha256': onnx_hashes,
                'archive_member_signature': hashlib.sha256(
                    json.dumps(archive_signature).encode('utf-8')
                ).hexdigest()}
        args.output_dir.mkdir(parents=True, exist_ok=args.resume)
        with FileLock(args.output_dir / '.evaluation.lock', timeout=0):
            journal = start_or_resume(args.output_dir, {**plan, 'case_ids': cases}, args.resume)
            records = restore_progress(journal, schedule)
            initial_count = len(records)
            if initial_count:
                print(f'Recovered {initial_count}/{len(schedule)} completed pairs', flush=True)
            stop = len(schedule)
            if args.max_pairs is not None:
                stop = min(stop, initial_count + args.max_pairs)
            last_case_id = None
            for index in range(initial_count, stop):
                case_id, model_id = schedule[index]
                case_index, model_index = divmod(index, len(EXPERIMENTS))
                if case_id != last_case_id:
                    volumes, target = read_case(archive, members[case_id], args.output_dir)
                    last_case_id = case_id
                channels = EXPERIMENTS[model_id]['in_channels']
                order = BACKENDS if (case_index + model_index) % 2 == 0 else BACKENDS[::-1]
                record = {'case_id': case_id, 'model_id': model_id,
                          'slice_count': target.shape[2], 'backend_order': order,
                          **measure_pair(models[model_id], volumes[:channels], target, order)}
                write_json(journal / f'{index + 1:04d}.json', record)
                records.append(record)
                print(f"Case {case_index + 1}/{len(cases)}, {model_id}: "
                      f"{record['quality']['changed_voxels']} differing voxels", flush=True)
            if len(records) < len(schedule):
                print(f'Paused with {len(records)}/{len(schedule)} pairs saved. Use --resume to continue.')
                return
            with (args.output_dir / 'cases.jsonl').open('w', encoding='utf-8') as local_report:
                local_report.writelines(json.dumps(record, allow_nan=False) + '\n' for record in records)
            aggregate = args.output_dir / 'summary.json'
            write_json(aggregate, {'protocol': plan, 'models': summarize(records)})
            print(f'Completed {len(records)} paired evaluations. Local aggregate: {aggregate}')


if __name__ == '__main__':
    raise SystemExit(main())
