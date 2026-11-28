"""
Dataset module for BraTS 2020 brain tumour segmentation.

Handles:
  1. Extracting the zip archive
  2. Loading NIfTI volumes with nibabel
  3. Extracting tumour-bearing 2D axial slices
  4. Z-score normalisation per volume
  5. Patient-level train/val/test splitting
  6. PyTorch Dataset class with optional augmentation
"""

import os
import zipfile
import glob
import pickle

import numpy as np
import nibabel as nib
import cv2
import albumentations as A
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
import torch
from tqdm import tqdm

from config import (
    DATA_ZIP_PATH, EXTRACTED_DATA_DIR, PROCESSED_DATA_DIR,
    BRATS_TRAINING_SUBDIR, IMAGE_SIZE, MIN_TUMOUR_PIXELS,
    SLICE_AXIS, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED,
    BATCH_SIZE, AUGMENTATION, AUG_HFLIP_PROB, AUG_VFLIP_PROB,
    AUG_ROTATE_LIMIT, AUG_ROTATE_PROB, AUG_BRIGHTNESS_LIMIT,
    AUG_CONTRAST_LIMIT, create_dirs,
)


# Step 1: Extract zip
def extract_dataset():
    """Extract the BraTS 2020 zip archive if not already extracted."""
    create_dirs()

    # Check if already extracted by looking for actual patient folders
    test_pattern = os.path.join(EXTRACTED_DATA_DIR, "**", "BraTS20_Training_001")
    already_extracted = len(glob.glob(test_pattern, recursive=True)) > 0

    if already_extracted:
        print("[INFO] Dataset already extracted. Skipping.")
        return

    if not os.path.exists(DATA_ZIP_PATH):
        print(f"[ERROR] Zip file not found: {DATA_ZIP_PATH}")
        print(f"[ERROR] Please update DATA_ZIP_PATH in config.py (line 20)")
        raise FileNotFoundError(f"Zip file not found: {DATA_ZIP_PATH}")

    print(f"[INFO] Extracting {DATA_ZIP_PATH} ...")
    print(f"[INFO] This may take several minutes for a 4GB file...")
    with zipfile.ZipFile(DATA_ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACTED_DATA_DIR)
    print("[INFO] Extraction complete.")


# Step 2: Discover patients
def get_patient_dirs():
    """Return sorted list of patient directory paths (training set only)."""
    # Try the expected path first
    base = os.path.join(EXTRACTED_DATA_DIR, BRATS_TRAINING_SUBDIR)
    patients = sorted(glob.glob(os.path.join(base, "BraTS20_Training_*")))

    # If not found, search recursively inside EXTRACTED_DATA_DIR
    if len(patients) == 0:
        print(f"[INFO] Patients not found at expected path: {base}")
        print(f"[INFO] Searching recursively in {EXTRACTED_DATA_DIR} ...")
        patients = sorted(glob.glob(
            os.path.join(EXTRACTED_DATA_DIR, "**", "BraTS20_Training_*"),
            recursive=True
        ))
        # Keep only directories (not files)
        patients = [p for p in patients if os.path.isdir(p)]
        # Remove duplicates (keep shortest/actual patient dirs)
        seen = set()
        unique = []
        for p in patients:
            name = os.path.basename(p)
            if name not in seen:
                seen.add(name)
                unique.append(p)
        patients = sorted(unique)

    if len(patients) == 0:
        print(f"[ERROR] No patient directories found!")
        print(f"[ERROR] Please check that the zip file was extracted correctly.")
        print(f"[ERROR] Expected folders like 'BraTS20_Training_001' inside:")
        print(f"        {EXTRACTED_DATA_DIR}")
        raise FileNotFoundError("No BraTS patient directories found.")

    print(f"[INFO] Found {len(patients)} patient directories.")
    print(f"[INFO] Example: {patients[0]}")
    return patients


# Step 3: Patient-level splitting
def split_patients(patient_dirs):
    """
    Split patients into train/val/test sets at the patient level.
    Returns dict with keys 'train', 'val', 'test', each a list of paths.
    """
    # First split: train vs (val+test)
    val_test_ratio = VAL_RATIO + TEST_RATIO
    train_dirs, valtest_dirs = train_test_split(
        patient_dirs, test_size=val_test_ratio, random_state=SEED
    )
    # Second split: val vs test (50-50 of the remaining)
    relative_test = TEST_RATIO / val_test_ratio
    val_dirs, test_dirs = train_test_split(
        valtest_dirs, test_size=relative_test, random_state=SEED
    )
    print(f"[INFO] Split: {len(train_dirs)} train, "
          f"{len(val_dirs)} val, {len(test_dirs)} test patients.")
    return {"train": train_dirs, "val": val_dirs, "test": test_dirs}


# Step 4: Preprocessing - extract 2D slices from 3D volumes
# Preserve these public imports for existing training/evaluation callers.
from preprocessing import z_score_normalise, remap_labels


def extract_slices_for_patient(patient_dir, modalities):
    """
    Extract tumour-bearing 2D axial slices from a single patient.

    Args:
        patient_dir: path to patient folder
        modalities: list of modality names, e.g. ['flair'] or ['flair', 't1ce']

    Returns:
        list of dicts: [{'image': np.array (H,W,C), 'mask': np.array (H,W)}, ...]
    """
    patient_id = os.path.basename(patient_dir)

    # Load segmentation volume
    seg_path = os.path.join(patient_dir, f"{patient_id}_seg.nii")
    if not os.path.exists(seg_path):
        seg_path = os.path.join(patient_dir, f"{patient_id}_seg.nii.gz")
    if not os.path.exists(seg_path):
        print(f"  [WARN] No segmentation file for {patient_id}. Skipping.")
        return []
    seg_vol = nib.load(seg_path).get_fdata().astype(np.int64)

    # Load modality volumes and normalise
    mod_volumes = []
    for mod in modalities:
        mod_path = os.path.join(patient_dir, f"{patient_id}_{mod}.nii")
        if not os.path.exists(mod_path):
            mod_path = os.path.join(patient_dir, f"{patient_id}_{mod}.nii.gz")
        if not os.path.exists(mod_path):
            print(f"  [WARN] Missing {mod} for {patient_id}. Skipping.")
            return []
        vol = nib.load(mod_path).get_fdata().astype(np.float32)
        vol = z_score_normalise(vol)
        mod_volumes.append(vol)

    num_slices = seg_vol.shape[SLICE_AXIS]
    samples = []

    for i in range(num_slices):
        # Extract axial slice
        seg_slice = seg_vol[:, :, i]

        # Skip slices with insufficient tumour content
        if np.sum(seg_slice > 0) < MIN_TUMOUR_PIXELS:
            continue

        # Stack modality slices -> (H, W, C)
        channels = []
        for vol in mod_volumes:
            channels.append(vol[:, :, i])
        image = np.stack(channels, axis=-1)  # (240, 240, C)

        # Resize image and mask
        image_resized = cv2.resize(
            image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
        )
        seg_resized = cv2.resize(
            seg_slice.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        ).astype(np.int64)

        # Remap labels
        seg_resized = remap_labels(seg_resized)

        # Ensure correct shape for single-channel
        if image_resized.ndim == 2:
            image_resized = image_resized[:, :, np.newaxis]

        samples.append({
            "image": image_resized,
            "mask": seg_resized,
            "patient_id": patient_id,
            "slice_idx": i,
        })

    return samples


def preprocess_and_save(patient_dirs_dict, modalities, tag):
    """
    Preprocess all patients and save slices to disk as .pkl files.

    Args:
        patient_dirs_dict: dict with 'train', 'val', 'test' patient lists
        modalities: list of modality names
        tag: experiment tag, e.g. 'flair' or 'flair_t1ce'
    """
    create_dirs()
    save_dir = os.path.join(PROCESSED_DATA_DIR, tag)
    os.makedirs(save_dir, exist_ok=True)

    marker = os.path.join(save_dir, ".processed")
    if os.path.exists(marker):
        print(f"[INFO] Processed data for '{tag}' already exists. Skipping.")
        return

    for split, dirs in patient_dirs_dict.items():
        split_samples = []
        print(f"[INFO] Processing {split} set ({len(dirs)} patients) for '{tag}'...")
        for pdir in tqdm(dirs, desc=f"  {split}"):
            samples = extract_slices_for_patient(pdir, modalities)
            split_samples.extend(samples)

        # Save to pickle
        save_path = os.path.join(save_dir, f"{split}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(split_samples, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[INFO] Saved {len(split_samples)} slices to {save_path}")

    with open(marker, "w") as f:
        f.write("done")


# Step 5: PyTorch Dataset
def get_augmentation_pipeline():
    """Return an Albumentations augmentation pipeline for training."""
    return A.Compose([
        A.HorizontalFlip(p=AUG_HFLIP_PROB),
        A.VerticalFlip(p=AUG_VFLIP_PROB),
        A.Rotate(limit=AUG_ROTATE_LIMIT, p=AUG_ROTATE_PROB,
                 border_mode=cv2.BORDER_CONSTANT),
        A.RandomBrightnessContrast(
            brightness_limit=AUG_BRIGHTNESS_LIMIT,
            contrast_limit=AUG_CONTRAST_LIMIT,
            p=0.3
        ),
    ])


class BraTSSliceDataset(Dataset):
    """
    PyTorch Dataset for 2D BraTS slices.

    Args:
        data_path: path to .pkl file containing list of sample dicts
        augment: whether to apply data augmentation
    """

    def __init__(self, data_path, augment=False):
        with open(data_path, "rb") as f:
            self.samples = pickle.load(f)
        self.augment = augment
        self.transform = get_augmentation_pipeline() if augment else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = sample["image"].copy()   # (H, W, C)
        mask = sample["mask"].copy()     # (H, W)

        # Apply augmentation
        if self.augment and self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        # Convert to tensors: image -> (C, H, W), mask -> (H, W)
        image = torch.from_numpy(image.transpose(2, 0, 1)).float()
        mask = torch.from_numpy(mask).long()

        return image, mask, sample["patient_id"]


# Step 6: DataLoader factory
def get_dataloaders(modality_tag):
    """
    Create train, val, and test DataLoaders for a given modality configuration.

    Args:
        modality_tag: e.g. 'flair' or 'flair_t1ce'

    Returns:
        dict with 'train', 'val', 'test' DataLoaders
    """
    data_dir = os.path.join(PROCESSED_DATA_DIR, modality_tag)

    train_ds = BraTSSliceDataset(
        os.path.join(data_dir, "train.pkl"), augment=AUGMENTATION
    )
    val_ds = BraTSSliceDataset(
        os.path.join(data_dir, "val.pkl"), augment=False
    )
    test_ds = BraTSSliceDataset(
        os.path.join(data_dir, "test.pkl"), augment=False
    )

    print(f"[INFO] Dataset sizes for '{modality_tag}': "
          f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    loaders = {
        "train": DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=2, pin_memory=True, drop_last=True
        ),
        "val": DataLoader(
            val_ds, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=2, pin_memory=True
        ),
        "test": DataLoader(
            test_ds, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=2, pin_memory=True
        ),
    }
    return loaders


# Main: run preprocessing pipeline
if __name__ == "__main__":
    # 1. Extract dataset
    extract_dataset()

    # 2. Discover patients
    patient_dirs = get_patient_dirs()

    # 3. Split patients
    splits = split_patients(patient_dirs)

    # 4. Preprocess for both modality configs
    print("\n=== Preprocessing FLAIR-only slices ===")
    preprocess_and_save(splits, modalities=["flair"], tag="flair")

    print("\n=== Preprocessing FLAIR + T1ce slices ===")
    preprocess_and_save(splits, modalities=["flair", "t1ce"], tag="flair_t1ce")

    print("\n[INFO] All preprocessing complete!")
