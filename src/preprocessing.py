"""Original array preprocessing, shared by training and CPU verification."""

import numpy as np


def z_score_normalise(volume):
    """Z-score normalise a volume (non-zero voxels only)."""
    mask = volume > 0
    if mask.sum() == 0:
        return volume.astype(np.float32)
    mean = volume[mask].mean()
    std = volume[mask].std()
    if std == 0:
        std = 1.0
    normalised = np.zeros_like(volume, dtype=np.float32)
    normalised[mask] = (volume[mask] - mean) / std
    return normalised


def remap_labels(seg_slice):
    """
    Remap BraTS labels to contiguous indices:
      0 -> 0 (background)
      1 -> 1 (NCR/NET)
      2 -> 2 (ED / peritumoral edema)
      4 -> 3 (ET / enhancing tumour)
    """
    remapped = np.zeros_like(seg_slice, dtype=np.int64)
    remapped[seg_slice == 1] = 1
    remapped[seg_slice == 2] = 2
    remapped[seg_slice == 4] = 3
    return remapped


