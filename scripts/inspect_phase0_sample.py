"""Local-only Phase 0 visual evidence; not a population quality benchmark."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import cv2
import nibabel as nib
import numpy as np
import torch
from config import EXPERIMENTS
from preprocessing import remap_labels
from verify_checkpoints import load_checkpoint, prepare_slice, read_volumes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    volumes = read_volumes(args.sample_dir / 'flair.nii', args.sample_dir / 't1ce.nii')
    reference = nib.load(args.sample_dir / 'flair.nii')
    segmentation = nib.load(args.sample_dir / 'seg.nii')
    assert segmentation.shape == reference.shape
    assert np.allclose(segmentation.affine, reference.affine, rtol=0, atol=1e-5)
    truth = segmentation.get_fdata()
    assert np.isfinite(truth).all() and set(np.unique(truth)) <= {0, 1, 2, 4}
    tumour = (truth > 0).sum(axis=(0, 1))
    brain = (volumes[0] > 0).sum(axis=(0, 1))
    empty = np.flatnonzero((tumour == 0) & (brain > 0))
    assert empty.size, 'No tumour-free brain slice in this case'
    indices = [int(tumour.argmax()), int(empty[brain[empty].argmax()])]
    torch.set_num_threads(1)
    panels, report = [], {'slices': indices, 'volume_shape': list(reference.shape),
                          'geometry_aligned': True, 'models': {},
                          'scope': 'One case from saved test results; no aggregate quality claim'}
    colors = np.array([[0, 0, 0], [0, 80, 255], [0, 220, 0], [255, 100, 0]], dtype=np.uint8)

    def panel(image, mask, title):
        # Display transpose only; never transpose model input.
        base = cv2.normalize(image.T, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
        selected = mask.T > 0
        base[selected] = (0.5 * base[selected] + 0.5 * colors[mask.T[selected]]).astype(np.uint8)
        base = cv2.resize(base, (256, 256), interpolation=cv2.INTER_NEAREST)
        result = cv2.copyMakeBorder(base, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(result, title, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1)
        return result

    images, targets = [], []
    for index in indices:
        images.append(cv2.resize(volumes[0][:, :, index], (128, 128)))
        targets.append(remap_labels(cv2.resize(truth[:, :, index].astype(np.float32),
                                               (128, 128), interpolation=cv2.INTER_NEAREST)))
    for row, index in enumerate(indices):
        panels.append([panel(images[row], np.zeros((128, 128), dtype=int), f'FLAIR slice {index}'),
                       panel(images[row], targets[row], 'Ground truth')])
    for model_id, spec in EXPERIMENTS.items():
        model, _ = load_checkpoint(model_id)
        report['models'][model_id] = []
        for row, index in enumerate(indices):
            tensor = prepare_slice(volumes[:spec['in_channels']], index)
            with torch.inference_mode():
                logits = model(tensor)
            assert tuple(logits.shape) == (1, 4, 128, 128) and torch.isfinite(logits).all()
            mask = logits.argmax(1)[0].numpy()
            panels[row].append(panel(images[row], mask, model_id))
            report['models'][model_id].append({'slice': index, 'labels': np.unique(mask).tolist(),
                'predicted_tumour_pixels_128': int((mask > 0).sum()),
                'ground_truth_tumour_pixels_128': int((targets[row] > 0).sum())})
        del model
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(args.output_dir / 'phase0_comparison.png'),
                       np.concatenate([np.concatenate(row, axis=1) for row in panels], axis=0))
    (args.output_dir / 'phase0_visual_checks.json').write_text(json.dumps(report, indent=2))
    print('Saved local comparison and checks. Rows: tumour-bearing, tumour-free brain slice.')


if __name__ == '__main__':
    main()
