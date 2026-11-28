"""
Visualization module for brain tumour segmentation.

Generates publication-quality figures for the dissertation:
  1. Training curves (loss and Dice over epochs)
  2. Qualitative segmentation results (image / ground truth / prediction)
  3. Box plots of Dice scores by sub-region and experiment
  4. Failure case analysis (worst-performing slices)
  5. Comparison bar charts across experiments
"""

import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import torch

from config import FIGURES_DIR, RESULTS_DIR, DEVICE, create_dirs


# ──────────────────────────────────────────────────────────────────────
# Colour map for tumour sub-regions
# ──────────────────────────────────────────────────────────────────────
LABEL_COLOURS = {
    0: [0, 0, 0],          # Background: black
    1: [255, 0, 0],        # NCR/NET: red
    2: [0, 255, 0],        # ED (edema): green
    3: [255, 255, 0],      # ET (enhancing): yellow
}

LABEL_NAMES = {
    0: "Background",
    1: "NCR/NET",
    2: "Edema",
    3: "Enhancing",
}


def mask_to_rgb(mask):
    """Convert a label mask to an RGB image for display."""
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for label, colour in LABEL_COLOURS.items():
        rgb[mask == label] = colour
    return rgb


# ──────────────────────────────────────────────────────────────────────
# 1. Training curves
# ──────────────────────────────────────────────────────────────────────
def plot_training_curves(experiment_name):
    """
    Plot training and validation loss + Dice scores over epochs.

    Args:
        experiment_name: experiment identifier (matches saved history file)
    """
    create_dirs()
    history_path = os.path.join(RESULTS_DIR, f"{experiment_name}_history.json")
    try:
        with open(history_path, "r") as f:
            history = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"[WARN] Could not load history for {experiment_name}. Skipping curve plot.")
        return

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curves
    axes[0].plot(epochs, history["train_loss"], "b-", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], "r-", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Training & Validation Loss - {experiment_name}")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Dice curves
    axes[1].plot(epochs, history["val_dice_wt"], "g-", label="WT Dice")
    axes[1].plot(epochs, history["val_dice_tc"], "b-", label="TC Dice")
    axes[1].plot(epochs, history["val_dice_et"], "r-", label="ET Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_title(f"Validation Dice Scores - {experiment_name}")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, f"{experiment_name}_training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Training curves saved to {save_path}")


def plot_all_training_curves(experiment_names):
    """Plot training curves for all experiments on the same figure."""
    create_dirs()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colours = {"unet_flair": "blue", "unet_flair_t1ce": "cyan",
               "attunet_flair": "red", "attunet_flair_t1ce": "orange"}

    for exp_name in experiment_names:
        history_path = os.path.join(RESULTS_DIR, f"{exp_name}_history.json")
        if not os.path.exists(history_path):
            continue
        try:
            with open(history_path, "r") as f:
                history = json.load(f)
        except json.JSONDecodeError:
            print(f"[WARN] Corrupted history file for {exp_name}. Skipping.")
            continue
        epochs = range(1, len(history["train_loss"]) + 1)
        colour = colours.get(exp_name, "gray")

        axes[0].plot(epochs, history["val_loss"], color=colour, label=exp_name)

        # Mean Dice
        mean_dice = [
            np.mean([wt, tc, et])
            for wt, tc, et in zip(
                history["val_dice_wt"], history["val_dice_tc"], history["val_dice_et"]
            )
        ]
        axes[1].plot(epochs, mean_dice, color=colour, label=exp_name)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].set_title("Validation Loss Comparison")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean Dice Score")
    axes[1].set_title("Mean Validation Dice Comparison")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "all_training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Combined training curves saved to {save_path}")


# ──────────────────────────────────────────────────────────────────────
# 2. Qualitative segmentation results
# ──────────────────────────────────────────────────────────────────────
@torch.no_grad()
def plot_qualitative_results(model, test_loader, experiment_name,
                             num_samples=8):
    """
    Plot side-by-side: MRI slice | Ground Truth | Prediction.

    Args:
        model: trained model
        test_loader: test DataLoader
        experiment_name: experiment identifier
        num_samples: number of sample slices to display
    """
    create_dirs()
    model.eval()

    images_list, masks_list, preds_list = [], [], []

    for images, masks, _ in test_loader:
        images = images.to(DEVICE)
        logits = model(images)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        for i in range(images.shape[0]):
            images_list.append(images[i, 0].cpu().numpy())  # First channel
            masks_list.append(masks[i].numpy())
            preds_list.append(preds[i])

            if len(images_list) >= num_samples:
                break
        if len(images_list) >= num_samples:
            break

    # Create legend patches
    legend_patches = [
        mpatches.Patch(color=np.array(LABEL_COLOURS[k]) / 255.0, label=LABEL_NAMES[k])
        for k in [1, 2, 3]
    ]

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes[np.newaxis, :]

    for i in range(num_samples):
        # MRI slice
        axes[i, 0].imshow(images_list[i], cmap="gray")
        axes[i, 0].set_title("MRI (FLAIR)" if i == 0 else "")
        axes[i, 0].axis("off")

        # Ground truth
        axes[i, 1].imshow(mask_to_rgb(masks_list[i]))
        axes[i, 1].set_title("Ground Truth" if i == 0 else "")
        axes[i, 1].axis("off")

        # Prediction
        axes[i, 2].imshow(mask_to_rgb(preds_list[i]))
        axes[i, 2].set_title("Prediction" if i == 0 else "")
        axes[i, 2].axis("off")

    fig.legend(handles=legend_patches, loc="lower center", ncol=3,
               fontsize=10, bbox_to_anchor=(0.5, 0.01))
    plt.suptitle(f"Qualitative Results: {experiment_name}", fontsize=14, y=1.0)
    plt.tight_layout()

    save_path = os.path.join(FIGURES_DIR, f"{experiment_name}_qualitative.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Qualitative results saved to {save_path}")


# ──────────────────────────────────────────────────────────────────────
# 3. Box plots of Dice scores
# ──────────────────────────────────────────────────────────────────────
def plot_dice_boxplots(experiment_names):
    """
    Create box plots comparing Dice scores across experiments for each
    sub-region (WT, TC, ET).
    """
    create_dirs()
    all_data = []

    for exp_name in experiment_names:
        csv_path = os.path.join(RESULTS_DIR, f"{exp_name}_patient_results.csv")
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        df["experiment"] = exp_name
        all_data.append(df)

    if not all_data:
        print("[WARN] No results found for box plots.")
        return

    combined = pd.concat(all_data, ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for idx, region in enumerate(["WT", "TC", "ET"]):
        region_data = combined[combined["region"] == region]
        sns.boxplot(
            data=region_data, x="experiment", y="dice",
            ax=axes[idx], palette="Set2"
        )
        axes[idx].set_title(f"Dice Score - {region}", fontsize=12)
        axes[idx].set_xlabel("")
        axes[idx].set_ylabel("Dice Score")
        axes[idx].set_ylim([0, 1])
        axes[idx].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "dice_boxplots.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Dice box plots saved to {save_path}")


# ──────────────────────────────────────────────────────────────────────
# 4. Comparison bar chart
# ──────────────────────────────────────────────────────────────────────
def plot_comparison_bar_chart(experiment_names):
    """
    Create a grouped bar chart comparing mean Dice, IoU, Sensitivity,
    and Specificity across experiments for each sub-region.
    """
    create_dirs()
    summaries = {}
    for exp_name in experiment_names:
        json_path = os.path.join(RESULTS_DIR, f"{exp_name}_summary.json")
        if os.path.exists(json_path):
            with open(json_path, "r") as f:
                summaries[exp_name] = json.load(f)

    if not summaries:
        print("[WARN] No summaries found for bar chart.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    bar_width = 0.18
    metrics_to_plot = ["dice", "iou", "sensitivity", "specificity"]
    colours = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]

    for idx, region in enumerate(["WT", "TC", "ET"]):
        x = np.arange(len(summaries))
        exp_names_sorted = list(summaries.keys())

        for m_idx, metric in enumerate(metrics_to_plot):
            values = [
                summaries[exp][region][metric]["mean"]
                for exp in exp_names_sorted
            ]
            errors = [
                summaries[exp][region][metric]["std"]
                for exp in exp_names_sorted
            ]
            axes[idx].bar(
                x + m_idx * bar_width, values, bar_width,
                yerr=errors, label=metric.capitalize() if idx == 0 else "",
                color=colours[m_idx], capsize=3, alpha=0.85
            )

        axes[idx].set_title(f"{region} Sub-region", fontsize=12)
        axes[idx].set_xticks(x + 1.5 * bar_width)
        axes[idx].set_xticklabels(exp_names_sorted, rotation=25, ha="right",
                                   fontsize=8)
        axes[idx].set_ylim([0, 1.05])
        axes[idx].set_ylabel("Score")
        axes[idx].grid(axis="y", alpha=0.3)

    axes[0].legend(fontsize=9)
    plt.suptitle("Performance Comparison Across Experiments", fontsize=14)
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "comparison_bar_chart.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Comparison bar chart saved to {save_path}")


# ──────────────────────────────────────────────────────────────────────
# 5. Failure case analysis
# ──────────────────────────────────────────────────────────────────────
@torch.no_grad()
def plot_failure_cases(model, test_loader, experiment_name, num_cases=6):
    """
    Identify and visualise the worst-performing slices (lowest Dice).

    This supports the failure analysis discussed in the dissertation
    (Research Question 4).

    Args:
        model: trained model
        test_loader: test DataLoader
        experiment_name: experiment identifier
        num_cases: number of failure cases to display
    """
    create_dirs()
    model.eval()

    # Collect all slices with their Dice scores
    slice_data = []

    for images, masks, patient_ids in test_loader:
        images = images.to(DEVICE)
        logits = model(images)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        masks_np = masks.numpy()
        images_np = images[:, 0].cpu().numpy()  # First channel

        for i in range(preds.shape[0]):
            # Compute WT Dice for this slice
            pred_wt = np.isin(preds[i], [1, 2, 3]).astype(float)
            target_wt = np.isin(masks_np[i], [1, 2, 3]).astype(float)
            intersection = (pred_wt * target_wt).sum()
            union = pred_wt.sum() + target_wt.sum()
            dice_wt = (2 * intersection + 1e-5) / (union + 1e-5)

            slice_data.append({
                "image": images_np[i],
                "mask": masks_np[i],
                "pred": preds[i],
                "dice_wt": dice_wt,
                "patient_id": patient_ids[i],
            })

    # Sort by Dice (worst first)
    slice_data.sort(key=lambda x: x["dice_wt"])
    worst = slice_data[:num_cases]

    # Create legend patches
    legend_patches = [
        mpatches.Patch(color=np.array(LABEL_COLOURS[k]) / 255.0, label=LABEL_NAMES[k])
        for k in [1, 2, 3]
    ]

    fig, axes = plt.subplots(num_cases, 3, figsize=(12, 4 * num_cases))
    if num_cases == 1:
        axes = axes[np.newaxis, :]

    for i, s in enumerate(worst):
        axes[i, 0].imshow(s["image"], cmap="gray")
        axes[i, 0].set_title(f"MRI - {s['patient_id']}\nDice(WT)={s['dice_wt']:.3f}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(mask_to_rgb(s["mask"]))
        axes[i, 1].set_title("Ground Truth" if i == 0 else "")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(mask_to_rgb(s["pred"]))
        axes[i, 2].set_title("Prediction" if i == 0 else "")
        axes[i, 2].axis("off")

    fig.legend(handles=legend_patches, loc="lower center", ncol=3,
               fontsize=10, bbox_to_anchor=(0.5, 0.01))
    plt.suptitle(f"Failure Cases (Worst WT Dice): {experiment_name}",
                 fontsize=14, y=1.0)
    plt.tight_layout()

    save_path = os.path.join(FIGURES_DIR, f"{experiment_name}_failure_cases.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Failure cases saved to {save_path}")


# ──────────────────────────────────────────────────────────────────────
# 6. Attention map visualisation (for Attention U-Net)
# ──────────────────────────────────────────────────────────────────────
def plot_statistical_results():
    """
    Plot the statistical comparison results as a heatmap of p-values.
    """
    create_dirs()
    stat_path = os.path.join(RESULTS_DIR, "statistical_comparison.csv")
    if not os.path.exists(stat_path):
        print("[WARN] No statistical comparison file found.")
        return

    df = pd.read_csv(stat_path)
    dice_df = df[df["metric"] == "dice"]

    # Pivot for heatmap
    pivot = dice_df.pivot_table(
        index="comparison", columns="region", values="p_value"
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        pivot, annot=True, fmt=".4f", cmap="RdYlGn_r",
        vmin=0, vmax=0.1, ax=ax, linewidths=0.5
    )
    ax.set_title("Wilcoxon Signed-Rank Test p-values (Dice Score)", fontsize=12)
    ax.set_ylabel("")

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "statistical_heatmap.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Statistical heatmap saved to {save_path}")


# ──────────────────────────────────────────────────────────────────────
# Generate all figures
# ──────────────────────────────────────────────────────────────────────
def generate_all_figures(experiment_names):
    """Generate all comparison figures (no model required)."""
    print("\n[INFO] Generating comparison figures...")
    plot_all_training_curves(experiment_names)
    plot_dice_boxplots(experiment_names)
    plot_comparison_bar_chart(experiment_names)
    plot_statistical_results()

    for exp_name in experiment_names:
        plot_training_curves(exp_name)

    print("[INFO] All figures generated!")
