"""
Training module for brain tumour segmentation models.

Implements:
  - Training loop with validation
  - Early stopping based on validation Dice score
  - Checkpoint saving (best model)
  - Training history logging
  - Reproducibility via fixed random seeds
"""

import os
import time
import json
import random

import numpy as np
import torch
from tqdm import tqdm

from config import (
    DEVICE, SEED, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE, CHECKPOINT_DIR, RESULTS_DIR,
    NUM_CLASSES, BASE_FILTERS, create_dirs,
)
from models.unet import UNet
from models.attention_unet import AttentionUNet
from losses import CombinedLoss
from metrics import compute_batch_metrics

# Reproducibility
def set_seed(seed=SEED):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Model factor
def build_model(model_name, in_channels):
    """
    Build a segmentation model.

    Args:
        model_name: 'unet' or 'attention_unet'
        in_channels: number of input channels
    Returns:
        nn.Module
    """
    if model_name == "unet":
        model = UNet(
            in_channels=in_channels,
            num_classes=NUM_CLASSES,
            base_filters=BASE_FILTERS,
        )
    elif model_name == "attention_unet":
        model = AttentionUNet(
            in_channels=in_channels,
            num_classes=NUM_CLASSES,
            base_filters=BASE_FILTERS,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model.to(DEVICE)

# Training one epoc
def train_one_epoch(model, loader, criterion, optimiser):
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for images, masks, _ in tqdm(loader, desc="  Train", leave=False):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        optimiser.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimiser.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)

# Validation one epoc
@torch.no_grad()
def validate_one_epoch(model, loader, criterion):
    """
    Validate for one epoch.
    Returns average loss and mean Dice scores for WT, TC, ET.
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_dice = {"WT": [], "TC": [], "ET": []}

    for images, masks, _ in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()
        num_batches += 1

        # Compute sub-region metrics
        batch_metrics = compute_batch_metrics(logits, masks)
        for sample_metrics in batch_metrics:
            for region in ["WT", "TC", "ET"]:
                all_dice[region].append(sample_metrics[region]["dice"])

    avg_loss = total_loss / max(num_batches, 1)
    mean_dice = {r: np.mean(v) for r, v in all_dice.items()}

    return avg_loss, mean_dice

# Full training pipelin
def train_model(model, train_loader, val_loader, experiment_name):
    """
    Full training pipeline with early stopping.

    Args:
        model: nn.Module to train
        train_loader: training DataLoader
        val_loader: validation DataLoader
        experiment_name: string identifier for saving checkpoints/logs

    Returns:
        model: trained model (best checkpoint loaded)
        history: dict with training history
    """
    create_dirs()
    set_seed()

    criterion = CombinedLoss()
    optimiser = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", factor=0.5, patience=3, verbose=True
    )

    # Training history
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_dice_wt": [],
        "val_dice_tc": [],
        "val_dice_et": [],
        "lr": [],
    }

    best_dice = 0.0
    patience_counter = 0
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{experiment_name}_best.pth")

    print(f"\n{'='*60}")
    print(f"Training: {experiment_name}")
    print(f"Device: {DEVICE}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'='*60}\n")

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        # Train
        train_loss = train_one_epoch(model, train_loader, criterion, optimiser)

        # Validate
        val_loss, val_dice = validate_one_epoch(model, val_loader, criterion)

        # Combined Dice (mean of WT, TC, ET) for early stopping
        mean_dice = np.mean([val_dice["WT"], val_dice["TC"], val_dice["ET"]])

        # Learning rate scheduling
        scheduler.step(mean_dice)
        current_lr = optimiser.param_groups[0]["lr"]

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_dice_wt"].append(val_dice["WT"])
        history["val_dice_tc"].append(val_dice["TC"])
        history["val_dice_et"].append(val_dice["ET"])
        history["lr"].append(current_lr)

        elapsed = time.time() - epoch_start

        print(
            f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Dice WT: {val_dice['WT']:.4f} TC: {val_dice['TC']:.4f} "
            f"ET: {val_dice['ET']:.4f} | "
            f"Mean: {mean_dice:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        # Early stopping check
        if mean_dice > best_dice:
            best_dice = mean_dice
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimiser_state_dict": optimiser.state_dict(),
                "best_dice": best_dice,
                "history": history,
            }, checkpoint_path)
            print(f"  -> Saved best model (Dice={best_dice:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"\n[INFO] Early stopping at epoch {epoch} "
                      f"(no improvement for {EARLY_STOPPING_PATIENCE} epochs).")
                break

    # Load best model
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"\n[INFO] Loaded best model from epoch {checkpoint['epoch']} "
          f"(Dice={checkpoint['best_dice']:.4f})")

    # Save training history (convert numpy floats to Python floats)
    history_serialisable = {}
    for key, values in history.items():
        history_serialisable[key] = [float(v) for v in values]
    history_path = os.path.join(RESULTS_DIR, f"{experiment_name}_history.json")
    with open(history_path, "w") as f:
        json.dump(history_serialisable, f, indent=2)
    print(f"[INFO] Training history saved to {history_path}")

    return model, history
