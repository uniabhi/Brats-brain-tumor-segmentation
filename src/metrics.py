"""
Evaluation metrics for brain tumour segmentation.

Computes per-class and sub-region metrics:
  - Dice Coefficient (DSC)
  - Intersection over Union (IoU / Jaccard Index)
  - Sensitivity (Recall / True Positive Rate)
  - Specificity (True Negative Rate)

BraTS sub-regions (after label remapping 4->3):
  - Whole Tumour (WT): classes 1 + 2 + 3
  - Tumour Core (TC):  classes 1 + 3
  - Enhancing Tumour (ET): class 3
"""

import numpy as np
import torch


def compute_metrics_per_class(pred, target, num_classes=4, smooth=1e-5):
    """
    Compute Dice, IoU, Sensitivity, Specificity for each class.

    Args:
        pred: (H, W) predicted class labels (numpy array)
        target: (H, W) ground truth class labels (numpy array)
        num_classes: number of classes
        smooth: smoothing factor to avoid division by zero

    Returns:
        dict: {class_idx: {'dice', 'iou', 'sensitivity', 'specificity'}}
    """
    results = {}
    total_pixels = pred.size

    for c in range(num_classes):
        pred_c = (pred == c).astype(np.float32)
        target_c = (target == c).astype(np.float32)

        tp = (pred_c * target_c).sum()
        fp = (pred_c * (1 - target_c)).sum()
        fn = ((1 - pred_c) * target_c).sum()
        tn = ((1 - pred_c) * (1 - target_c)).sum()

        dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
        iou = (tp + smooth) / (tp + fp + fn + smooth)
        sensitivity = (tp + smooth) / (tp + fn + smooth)
        specificity = (tn + smooth) / (tn + fp + smooth)

        results[c] = {
            "dice": dice,
            "iou": iou,
            "sensitivity": sensitivity,
            "specificity": specificity,
        }

    return results


def compute_subregion_metrics(pred, target, smooth=1e-5):
    """
    Compute metrics for BraTS tumour sub-regions.

    Sub-regions (after remapping):
      WT (Whole Tumour):     classes {1, 2, 3}
      TC (Tumour Core):      classes {1, 3}
      ET (Enhancing Tumour): class {3}

    Args:
        pred: (H, W) predicted labels
        target: (H, W) ground truth labels

    Returns:
        dict: {'WT': {...}, 'TC': {...}, 'ET': {...}}
    """
    subregions = {
        "WT": [1, 2, 3],    # Whole Tumour
        "TC": [1, 3],       # Tumour Core
        "ET": [3],           # Enhancing Tumour
    }

    results = {}
    for name, classes in subregions.items():
        pred_mask = np.isin(pred, classes).astype(np.float32)
        target_mask = np.isin(target, classes).astype(np.float32)

        tp = (pred_mask * target_mask).sum()
        fp = (pred_mask * (1 - target_mask)).sum()
        fn = ((1 - pred_mask) * target_mask).sum()
        tn = ((1 - pred_mask) * (1 - target_mask)).sum()

        dice = (2.0 * tp + smooth) / (2.0 * tp + fp + fn + smooth)
        iou = (tp + smooth) / (tp + fp + fn + smooth)
        sensitivity = (tp + smooth) / (tp + fn + smooth)
        specificity = (tn + smooth) / (tn + fp + smooth)

        results[name] = {
            "dice": dice,
            "iou": iou,
            "sensitivity": sensitivity,
            "specificity": specificity,
        }

    return results


def compute_batch_metrics(logits, targets):
    """
    Compute sub-region metrics for a batch of predictions.

    Args:
        logits: (B, C, H, W) tensor of raw model output
        targets: (B, H, W) tensor of ground truth labels

    Returns:
        list of dicts, one per sample in batch
    """
    preds = torch.argmax(logits, dim=1).cpu().numpy()  # (B, H, W)
    targets_np = targets.cpu().numpy()

    batch_results = []
    for i in range(preds.shape[0]):
        metrics = compute_subregion_metrics(preds[i], targets_np[i])
        batch_results.append(metrics)

    return batch_results


def aggregate_patient_metrics(all_metrics):
    """
    Aggregate slice-level metrics by patient.

    Args:
        all_metrics: list of (patient_id, metrics_dict) tuples

    Returns:
        dict: {patient_id: {subregion: {metric: mean_value}}}
    """
    from collections import defaultdict

    patient_slices = defaultdict(list)
    for patient_id, metrics in all_metrics:
        patient_slices[patient_id].append(metrics)

    patient_results = {}
    for patient_id, slice_metrics_list in patient_slices.items():
        aggregated = {}
        for subregion in ["WT", "TC", "ET"]:
            aggregated[subregion] = {}
            for metric in ["dice", "iou", "sensitivity", "specificity"]:
                values = [m[subregion][metric] for m in slice_metrics_list]
                aggregated[subregion][metric] = np.mean(values)
        patient_results[patient_id] = aggregated

    return patient_results


if __name__ == "__main__":
    # Quick test
    pred = np.random.randint(0, 4, (128, 128))
    target = np.random.randint(0, 4, (128, 128))

    per_class = compute_metrics_per_class(pred, target)
    print("Per-class metrics:")
    for c, m in per_class.items():
        print(f"  Class {c}: Dice={m['dice']:.4f}, IoU={m['iou']:.4f}")

    subregion = compute_subregion_metrics(pred, target)
    print("\nSub-region metrics:")
    for name, m in subregion.items():
        print(f"  {name}: Dice={m['dice']:.4f}, IoU={m['iou']:.4f}, "
              f"Sens={m['sensitivity']:.4f}, Spec={m['specificity']:.4f}")
