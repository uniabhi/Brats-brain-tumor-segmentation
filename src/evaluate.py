"""
Evaluation module for brain tumour segmentation.

Implements:
  - Per-patient test-set evaluation
  - Sub-region metrics (WT, TC, ET)
  - Statistical comparison across experiments (Wilcoxon signed-rank test)
  - Results saved as CSV and JSON
"""

import os
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from tqdm import tqdm

from config import DEVICE, RESULTS_DIR, CHECKPOINT_DIR, NUM_CLASSES, create_dirs
from metrics import compute_subregion_metrics, aggregate_patient_metrics


# Test-set evaluation
@torch.no_grad()
def evaluate_model(model, test_loader, experiment_name):
    """
    Evaluate a trained model on the test set.

    Computes per-slice metrics, aggregates by patient, and saves results.

    Args:
        model: trained nn.Module
        test_loader: test DataLoader
        experiment_name: string identifier

    Returns:
        patient_results: dict {patient_id: {subregion: {metric: value}}}
        summary: dict with mean +/- std for each metric
    """
    create_dirs()
    model.eval()

    all_metrics = []  # list of (patient_id, metrics_dict)

    print(f"\n[INFO] Evaluating {experiment_name} on test set...")
    for images, masks, patient_ids in tqdm(test_loader, desc="  Test"):
        images = images.to(DEVICE)
        logits = model(images)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        masks_np = masks.numpy()

        for i in range(preds.shape[0]):
            metrics = compute_subregion_metrics(preds[i], masks_np[i])
            all_metrics.append((patient_ids[i], metrics))

    # Aggregate by patient
    patient_results = aggregate_patient_metrics(all_metrics)

    # Compute summary statistics
    summary = compute_summary(patient_results)

    # Save results
    save_results(patient_results, summary, experiment_name)

    # Print summary
    print_summary(summary, experiment_name)

    return patient_results, summary


def compute_summary(patient_results):
    """
    Compute mean +/- std across patients for each sub-region and metric.

    Args:
        patient_results: {patient_id: {subregion: {metric: value}}}

    Returns:
        dict: {subregion: {metric: {'mean': float, 'std': float}}}
    """
    summary = {}
    for subregion in ["WT", "TC", "ET"]:
        summary[subregion] = {}
        for metric in ["dice", "iou", "sensitivity", "specificity"]:
            values = [
                patient_results[pid][subregion][metric]
                for pid in patient_results
            ]
            summary[subregion][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
                "values": [float(v) for v in values],  # for statistical tests
            }
    return summary


def print_summary(summary, experiment_name):
    """Print a formatted summary table."""
    print(f"\n{'='*70}")
    print(f"Results: {experiment_name}")
    print(f"{'='*70}")
    print(f"{'Region':<6} | {'Dice':>14} | {'IoU':>14} | "
          f"{'Sensitivity':>14} | {'Specificity':>14}")
    print("-" * 70)
    for region in ["WT", "TC", "ET"]:
        m = summary[region]
        print(
            f"{region:<6} | "
            f"{m['dice']['mean']:.4f} +/- {m['dice']['std']:.4f} | "
            f"{m['iou']['mean']:.4f} +/- {m['iou']['std']:.4f} | "
            f"{m['sensitivity']['mean']:.4f} +/- {m['sensitivity']['std']:.4f} | "
            f"{m['specificity']['mean']:.4f} +/- {m['specificity']['std']:.4f}"
        )
    print(f"{'='*70}\n")


def save_results(patient_results, summary, experiment_name):
    """Save results as CSV and JSON."""
    create_dirs()

    # Save per-patient results as CSV
    rows = []
    for pid, regions in patient_results.items():
        for region, metrics in regions.items():
            rows.append({
                "patient_id": pid,
                "region": region,
                "dice": metrics["dice"],
                "iou": metrics["iou"],
                "sensitivity": metrics["sensitivity"],
                "specificity": metrics["specificity"],
            })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, f"{experiment_name}_patient_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Per-patient results saved to {csv_path}")

    # Save summary as JSON (without the per-patient values list)
    summary_clean = {}
    for region in summary:
        summary_clean[region] = {}
        for metric in summary[region]:
            summary_clean[region][metric] = {
                "mean": summary[region][metric]["mean"],
                "std": summary[region][metric]["std"],
            }
    json_path = os.path.join(RESULTS_DIR, f"{experiment_name}_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary_clean, f, indent=2)
    print(f"[INFO] Summary saved to {json_path}")


# Statistical comparison (Wilcoxon signed-rank test)
def statistical_comparison(summaries, experiment_pairs=None):
    """
    Perform pairwise Wilcoxon signed-rank tests between experiments.

    This tests whether the Dice scores of two models are significantly
    different at the patient level (paired test, as both models are
    evaluated on the same patients).

    Args:
        summaries: dict {experiment_name: summary_dict}
        experiment_pairs: list of (exp1, exp2) tuples to compare.
            If None, compares all meaningful pairs.

    Returns:
        DataFrame with statistical test results
    """
    if experiment_pairs is None:
        # Default comparisons aligned with research questions
        experiment_pairs = [
            # RQ2: Effect of attention (same modality)
            ("unet_flair", "attunet_flair"),
            ("unet_flair_t1ce", "attunet_flair_t1ce"),
            # RQ3: Effect of multi-modal input (same architecture)
            ("unet_flair", "unet_flair_t1ce"),
            ("attunet_flair", "attunet_flair_t1ce"),
        ]

    results = []
    for exp1, exp2 in experiment_pairs:
        if exp1 not in summaries or exp2 not in summaries:
            print(f"[WARN] Skipping comparison {exp1} vs {exp2}: "
                  f"results not available.")
            continue

        for region in ["WT", "TC", "ET"]:
            for metric in ["dice", "iou"]:
                values1 = summaries[exp1][region][metric]["values"]
                values2 = summaries[exp2][region][metric]["values"]

                # Ensure same number of patients
                n = min(len(values1), len(values2))
                v1 = np.array(values1[:n])
                v2 = np.array(values2[:n])

                # Wilcoxon signed-rank test
                try:
                    stat, p_value = wilcoxon(v1, v2)
                except ValueError:
                    # All differences are zero
                    stat, p_value = 0.0, 1.0

                significant = p_value < 0.05

                results.append({
                    "comparison": f"{exp1} vs {exp2}",
                    "region": region,
                    "metric": metric,
                    f"{exp1}_mean": float(np.mean(v1)),
                    f"{exp2}_mean": float(np.mean(v2)),
                    "difference": float(np.mean(v2) - np.mean(v1)),
                    "wilcoxon_stat": float(stat),
                    "p_value": float(p_value),
                    "significant_p05": significant,
                })

    df = pd.DataFrame(results)

    # Save
    stat_path = os.path.join(RESULTS_DIR, "statistical_comparison.csv")
    df.to_csv(stat_path, index=False)
    print(f"\n[INFO] Statistical comparison saved to {stat_path}")

    # Print
    print(f"\n{'='*90}")
    print("Statistical Comparison (Wilcoxon Signed-Rank Test)")
    print(f"{'='*90}")
    for _, row in df.iterrows():
        sig = "*" if row["significant_p05"] else " "
        print(
            f"{sig} {row['comparison']:<35} | "
            f"{row['region']:<3} {row['metric']:<5} | "
            f"diff={row['difference']:+.4f} | "
            f"p={row['p_value']:.4f}"
        )
    print(f"{'='*90}")
    print("* = statistically significant at p < 0.05\n")

    return df
