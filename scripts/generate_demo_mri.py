"""Generate the synthetic NIfTI inputs used in the NeuroSeg README demo."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

SHAPE = (176, 192, 13)
AFFINE = np.diag([1.25, 1.25, 2.0, 1.0])


def gaussian_smooth(volume, sigmas):
    """Apply separable Gaussian smoothing with reflected edges."""
    for axis, sigma in enumerate(sigmas):
        radius = int(4 * sigma + 0.5)
        offsets = np.arange(-radius, radius + 1)
        weights = np.exp(-0.5 * (offsets / sigma) ** 2)
        weights /= weights.sum()
        along_axis = np.moveaxis(volume, axis, 0)
        padded = np.pad(along_axis, ((radius, radius), (0, 0), (0, 0)), mode='symmetric')
        smoothed = np.zeros_like(along_axis)
        for shift, weight in enumerate(weights):
            smoothed += weight * padded[shift:shift + along_axis.shape[0]]
        volume = np.moveaxis(smoothed, 0, axis)
    return volume


def generate_phantom():
    """Construct aligned FLAIR, T1ce, and BraTS labels from geometry and seeded noise."""
    rng = np.random.default_rng(42)
    x, y, z = np.meshgrid(
        np.linspace(-1, 1, SHAPE[0]), np.linspace(-1, 1, SHAPE[1]),
        np.linspace(-0.30, 0.30, SHAPE[2]), indexing='ij',
    )

    def ellipsoid(cx, cy, cz, rx, ry, rz):
        return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2

    angle = np.arctan2(y, x)
    folds = .018 * np.sin(14 * angle + 9 * z) + .02 * np.cos(23 * angle - 5 * z)
    head = ellipsoid(0, 0, 0, .90, .98, 1.2)
    brain_edge = ellipsoid(0, .015, 0, .77, .88, 1.1) + folds
    brain = (brain_edge < 1) & ((abs(x) > .009) | (abs(y) < .35))
    white_matter = (brain_edge < .78 + .055 * np.sin(13 * angle + z)) & brain
    ventricles = np.minimum(
        ellipsoid(-.114, .035 - .13 * y, 0, .075, .20, .6),
        ellipsoid(.114, .035 - .13 * y, 0, .072, .21, .6),
    ) < 1
    edema = ellipsoid(.33, -.28, .04, .26, .26, .27) + .095 * np.sin(16 * x + 11 * y)
    core = ellipsoid(.37, -.30, .05, .135, .15, .19)
    center = ellipsoid(.37, -.30, .05, .065, .079, .11)
    labels = np.zeros(SHAPE, dtype=np.uint8)
    labels[(edema < 1) & brain] = 2
    labels[(core < 1) & brain] = 4
    labels[(center < 1) & brain] = 1

    noise = rng.normal(0, 2, SHAPE)
    texture = 55 * gaussian_smooth(rng.normal(0, 1, SHAPE), (2.1, 2.1, .65))
    texture += 4 * np.sin(10 * x + 13 * y) + 3 * np.cos(21 * x - 8 * y)
    texture = (texture + noise) * brain

    flair = np.where(head < 1, 16.0, 0.0)
    flair[(head < 1) & (head > .94)] = 45
    flair[brain], flair[white_matter], flair[ventricles] = 107, 86, 13
    flair[labels == 2] = 166
    flair[labels == 4] = 154
    flair[labels == 1] = 120

    t1ce = np.where(head < 1, 19.0, 0.0)
    t1ce[(head < 1) & (head > .94)] = 82
    t1ce[brain], t1ce[white_matter], t1ce[ventricles] = 84, 107, 12
    t1ce[labels == 2] = 70
    t1ce[labels == 4] = 194
    t1ce[labels == 1] = 53

    def finish(image):
        smoothed = gaussian_smooth(image + texture, (.67, .67, .38))
        return np.where(head < 1, np.maximum(0, smoothed), 0).astype(np.float32)

    return {
        'phantom-flair.nii.gz': finish(flair),
        'phantom-t1ce.nii.gz': finish(t1ce),
        'phantom-seg.nii.gz': labels,
    }


def write_phantom(output_dir):
    """Write the three files to a new directory so prior inputs remain intact."""
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, array in generate_phantom().items():
        image = nib.Nifti1Image(array, AFFINE)
        image.header.set_xyzt_units('mm')
        nib.save(image, output_dir / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory for the three volumes')
    args = parser.parse_args()
    try:
        write_phantom(args.output_dir)
    except FileExistsError:
        parser.error(f'Choose a new output directory. Already exists: {args.output_dir}')
    print(f'Saved synthetic FLAIR, T1ce, and segmentation to {args.output_dir}')


if __name__ == '__main__':
    main()
