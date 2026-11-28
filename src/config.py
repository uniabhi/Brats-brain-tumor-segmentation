"""
Configuration file for Brain Tumour Segmentation experiments.

Defines all hyperparameters, paths, and experimental settings for the
2x2 factorial study: (U-Net vs Attention U-Net) x (FLAIR vs FLAIR+T1ce).
"""

import os
import torch


# Reproducibility
SEED = 42

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ZIP_PATH = os.path.join(PROJECT_ROOT, r"C:\Projects-Mlops\RAVI-ddissrtn\cclaude--Dissertation\archive.zip")
EXTRACTED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# Path inside the zip file where training data lives
BRATS_TRAINING_SUBDIR = r"C:\Projects-Mlops\RAVI-ddissrtn\cclaude--Dissertation\data\raw"

# Data parameters
IMAGE_SIZE = 128                    # Resize slices to IMAGE_SIZE x IMAGE_SIZE
MIN_TUMOUR_PIXELS = 50              # Min non-zero mask pixels to keep a slice
SLICE_AXIS = 2                      # Axial slices (z-axis)

# Patient-level split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# BraTS label mapping
# Original BraTS labels: 0=background, 1=NCR/NET, 2=ED, 4=ET (no label 3)
# Sub-regions for evaluation:
#   Whole Tumour (WT): labels 1 + 2 + 4
#   Tumour Core (TC):  labels 1 + 4
#   Enhancing Tumour (ET): label 4
NUM_CLASSES = 4  # background + 3 tumour sub-labels (mapped: 0,1,2,3)
# We remap label 4 -> 3 for contiguous class indices

# Training hyperparameters
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
EARLY_STOPPING_PATIENCE = 7

# Loss weights
DICE_WEIGHT = 1.0
CE_WEIGHT = 1.0

# Model parameters
BASE_FILTERS = 32  # Number of filters in the first encoder block

# Data augmentation (training only)
AUGMENTATION = True
AUG_HFLIP_PROB = 0.5
AUG_VFLIP_PROB = 0.5
AUG_ROTATE_LIMIT = 15
AUG_ROTATE_PROB = 0.5
AUG_BRIGHTNESS_LIMIT = 0.1
AUG_CONTRAST_LIMIT = 0.1

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Experiment definitions (2x2 matrix)
EXPERIMENTS = {
    "unet_flair": {
        "model": "unet",
        "modalities": ["flair"],
        "in_channels": 1,
    },
    "unet_flair_t1ce": {
        "model": "unet",
        "modalities": ["flair", "t1ce"],
        "in_channels": 2,
    },
    "attunet_flair": {
        "model": "attention_unet",
        "modalities": ["flair"],
        "in_channels": 1,
    },
    "attunet_flair_t1ce": {
        "model": "attention_unet",
        "modalities": ["flair", "t1ce"],
        "in_channels": 2,
    },
}

# Utility: create directories
def create_dirs():
    """Create all output directories if they don't exist."""
    for d in [EXTRACTED_DATA_DIR, PROCESSED_DATA_DIR, OUTPUT_DIR,
              CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)
