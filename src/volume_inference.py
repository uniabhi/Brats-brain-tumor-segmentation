"""Local CPU full-volume inference; no reorientation, filtering or training."""
import argparse
import json
import time
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch

from config import CHECKPOINT_DIR, EXPERIMENTS, IMAGE_SIZE, NUM_CLASSES
from preprocessing import z_score_normalise
from verify_checkpoints import load_checkpoint


def load_inputs(flair, t1ce=None):
    """Read local NIfTI inputs and retain the FLAIR spatial reference."""
    images = []
    volumes = []
    for path in [flair] + ([t1ce] if t1ce is not None else []):
        if not str(path).lower().endswith(('.nii', '.nii.gz')):
            raise ValueError('Expected .nii or .nii.gz input')
        image = nib.load(str(path), mmap=False)
        if len(image.shape) != 3 or not all(image.shape):
            raise ValueError('Expected nonempty 3D MRI')
        if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-10:
            raise ValueError('Invalid spatial affine')
        if images and (image.shape != images[0].shape or not np.allclose(
                image.affine, images[0].affine, rtol=0, atol=1e-5)):
            raise ValueError('FLAIR and T1ce geometry must match')
        volume = image.get_fdata(dtype=np.float32)
        if not np.isfinite(volume).all():
            raise ValueError('MRI contains non-finite voxels')
        images.append(image)
        volumes.append(volume)
    return images[0], volumes


def predict_volume(model, volumes):
    """Normalize once per modality, then infer every axis-2 slice on CPU.

    The slice tensor contract matches verify_checkpoints.prepare_slice exactly.
    Return original-shape uint8 BraTS labels and measured aggregate forward time.
    """
    if len(volumes) not in (1, 2):
        raise ValueError('Expected FLAIR or FLAIR + T1ce')
    shape = np.shape(volumes[0])
    if len(shape) != 3 or not all(shape):
        raise ValueError('Expected nonempty 3D MRI')
    normalized = []
    for volume in volumes:
        volume = np.asarray(volume, dtype=np.float32)
        if volume.shape != shape or not np.isfinite(volume).all():
            raise ValueError('Volumes must have matching shapes and finite voxels')
        normalized.append(z_score_normalise(volume))
    mask = np.empty(shape, dtype=np.uint8)
    inverse_labels = np.array([0, 1, 2, 4], dtype=np.uint8)
    forward_ms = 0.0
    model.cpu().eval()
    with torch.inference_mode():
        for index in range(shape[2]):
            channels = np.stack([volume[:, :, index] for volume in normalized], axis=-1)
            resized = cv2.resize(channels, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            if resized.ndim == 2:
                resized = resized[:, :, None]
            tensor = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).unsqueeze(0)
            start = time.perf_counter()
            logits = model(tensor)
            forward_ms += (time.perf_counter() - start) * 1000
            if tuple(logits.shape) != (1, NUM_CLASSES, IMAGE_SIZE, IMAGE_SIZE) or not torch.isfinite(logits).all():
                raise ValueError('Invalid model output')
            internal = logits.argmax(1)[0].numpy().astype(np.uint8)
            restored = cv2.resize(internal, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            mask[:, :, index] = inverse_labels[restored]
    return mask, forward_ms


def export_mask(mask, reference, output):
    """Write a discrete mask preserving affine, qform, sform and voxel sizes."""
    output = Path(output)
    if not str(output).lower().endswith(('.nii', '.nii.gz')):
        raise ValueError('Output must end in .nii or .nii.gz')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    if mask.shape != reference.shape or not np.isin(mask, [0, 1, 2, 4]).all():
        raise ValueError('Mask must match reference shape and use BraTS labels 0,1,2,4')
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)
    header['cal_min'], header['cal_max'] = 0, 4
    header.set_intent('none')
    image = type(reference)(mask.astype(np.uint8), reference.affine, header)
    for name in ('qform', 'sform'):
        matrix, code = getattr(reference, f'get_{name}')(coded=True)
        getattr(image, f'set_{name}')(matrix, int(code))
    output.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=EXPERIMENTS)
    parser.add_argument('--flair', type=Path, required=True)
    parser.add_argument('--t1ce', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint-dir', type=Path, default=Path(CHECKPOINT_DIR))
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    channels = EXPERIMENTS[args.model]['in_channels']
    if (channels == 2) != (args.t1ce is not None):
        parser.error('Supply T1ce exactly when using a two-channel model')
    if args.threads < 1 or args.output.exists():
        parser.error('Threads must be positive and output must not already exist')
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    reference, volumes = load_inputs(args.flair, args.t1ce)
    model, metadata = load_checkpoint(args.model, args.checkpoint_dir)
    mask, forward_ms = predict_volume(model, volumes)
    export_mask(mask, reference, args.output)
    print(json.dumps({'model_id': args.model, 'checkpoint_sha256': metadata['sha256'],
                      'shape': list(mask.shape), 'labels': np.unique(mask).tolist(),
                      'slices_processed': mask.shape[2], 'forward_ms': forward_ms,
                      'total_ms': (time.perf_counter() - start) * 1000,
                      'output': str(args.output), 'scope': 'research-only; no quality metrics'}))


if __name__ == '__main__':
    main()
