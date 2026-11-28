"""
Main experiment runner for the brain tumour segmentation study.

Executes the full 2x2 factorial experiment:
  1. Extracts and preprocesses the BraTS 2020 dataset
  2. Trains 4 models: (U-Net / Attention U-Net) x (FLAIR / FLAIR+T1ce)
  3. Evaluates all models on the test set
  4. Runs statistical comparisons (Wilcoxon signed-rank test)
  5. Generates all figures for the dissertation

Usage:
  python run_experiments.py                  # Run everything
  python run_experiments.py --preprocess     # Only preprocess
  python run_experiments.py --train          # Only train
  python run_experiments.py --evaluate       # Only evaluate
  python run_experiments.py --visualize      # Only generate figures
"""

import argparse
import sys
import os

# Ensure src directory is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import EXPERIMENTS, CHECKPOINT_DIR, DEVICE, NUM_CLASSES, BASE_FILTERS, create_dirs
from dataset import (
    extract_dataset, get_patient_dirs, split_patients,
    preprocess_and_save, get_dataloaders,
)
from train import train_model, build_model, set_seed
from evaluate import evaluate_model, statistical_comparison
from visualize import (
    plot_training_curves, plot_qualitative_results, plot_failure_cases,
    generate_all_figures,
)

import torch


def run_preprocessing():
    """Step 1: Extract dataset and preprocess 2D slices."""
    print("\n" + "=" * 60)
    print("STEP 1: DATA PREPROCESSING")
    print("=" * 60)

    extract_dataset()
    patient_dirs = get_patient_dirs()
    splits = split_patients(patient_dirs)

    # Preprocess for FLAIR-only
    preprocess_and_save(splits, modalities=["flair"], tag="flair")

    # Preprocess for FLAIR + T1ce
    preprocess_and_save(splits, modalities=["flair", "t1ce"], tag="flair_t1ce")

    print("\n[INFO] Preprocessing complete!")


def run_training():
    """Step 2: Train all 4 models."""
    print("\n" + "=" * 60)
    print("STEP 2: MODEL TRAINING")
    print("=" * 60)

    trained_models = {}

    for exp_name, exp_config in EXPERIMENTS.items():
        print(f"\n{'─'*60}")
        print(f"Experiment: {exp_name}")
        print(f"  Model:      {exp_config['model']}")
        print(f"  Modalities: {exp_config['modalities']}")
        print(f"  Channels:   {exp_config['in_channels']}")
        print(f"{'─'*60}")

        # Skip if already trained (checkpoint exists)
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}_best.pth")
        if os.path.exists(checkpoint_path):
            print(f"[INFO] Checkpoint already exists for {exp_name}. Skipping training.")
            model = build_model(exp_config["model"], exp_config["in_channels"])
            checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[INFO] Loaded model from epoch {checkpoint['epoch']} "
                  f"(Dice={checkpoint['best_dice']:.4f})")
            trained_models[exp_name] = model
            continue

        set_seed()

        # Determine modality tag for data loading
        modality_tag = "_".join(exp_config["modalities"])
        loaders = get_dataloaders(modality_tag)

        # Build model
        model = build_model(exp_config["model"], exp_config["in_channels"])

        # Train
        model, history = train_model(
            model, loaders["train"], loaders["val"], exp_name
        )
        trained_models[exp_name] = model

    print("\n[INFO] All models trained!")
    return trained_models


def run_evaluation(trained_models=None):
    """Step 3: Evaluate all models and run statistical tests."""
    print("\n" + "=" * 60)
    print("STEP 3: EVALUATION & STATISTICAL ANALYSIS")
    print("=" * 60)

    all_summaries = {}

    for exp_name, exp_config in EXPERIMENTS.items():
        # Load model from checkpoint if not provided
        if trained_models and exp_name in trained_models:
            model = trained_models[exp_name]
        else:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}_best.pth")
            if not os.path.exists(checkpoint_path):
                print(f"[WARN] No checkpoint found for {exp_name}. Skipping.")
                continue
            model = build_model(exp_config["model"], exp_config["in_channels"])
            checkpoint = torch.load(
                checkpoint_path, map_location=DEVICE, weights_only=False
            )
            model.load_state_dict(checkpoint["model_state_dict"])

        # Get test loader
        modality_tag = "_".join(exp_config["modalities"])
        loaders = get_dataloaders(modality_tag)

        # Evaluate
        patient_results, summary = evaluate_model(model, loaders["test"], exp_name)
        all_summaries[exp_name] = summary

    # Statistical comparison
    if len(all_summaries) >= 2:
        statistical_comparison(all_summaries)

    print("\n[INFO] Evaluation complete!")
    return all_summaries


def run_visualization(trained_models=None):
    """Step 4: Generate all figures."""
    print("\n" + "=" * 60)
    print("STEP 4: VISUALIZATION")
    print("=" * 60)

    experiment_names = list(EXPERIMENTS.keys())

    # Generate comparison figures (no model needed)
    generate_all_figures(experiment_names)

    # Generate qualitative results and failure cases (model needed)
    for exp_name, exp_config in EXPERIMENTS.items():
        if trained_models and exp_name in trained_models:
            model = trained_models[exp_name]
        else:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{exp_name}_best.pth")
            if not os.path.exists(checkpoint_path):
                print(f"[WARN] No checkpoint for {exp_name}. "
                      f"Skipping qualitative visualisation.")
                continue
            model = build_model(exp_config["model"], exp_config["in_channels"])
            checkpoint = torch.load(
                checkpoint_path, map_location=DEVICE, weights_only=False
            )
            model.load_state_dict(checkpoint["model_state_dict"])

        modality_tag = "_".join(exp_config["modalities"])
        loaders = get_dataloaders(modality_tag)

        plot_qualitative_results(model, loaders["test"], exp_name)
        plot_failure_cases(model, loaders["test"], exp_name)

    print("\n[INFO] All visualisations complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Brain Tumour Segmentation - Experiment Runner"
    )
    parser.add_argument("--preprocess", action="store_true",
                        help="Only run preprocessing")
    parser.add_argument("--train", action="store_true",
                        help="Only run training")
    parser.add_argument("--evaluate", action="store_true",
                        help="Only run evaluation")
    parser.add_argument("--visualize", action="store_true",
                        help="Only generate figures")
    args = parser.parse_args()

    create_dirs()

    # If no specific flag is set, run everything
    run_all = not (args.preprocess or args.train or args.evaluate or args.visualize)

    print("=" * 60)
    print("BRAIN TUMOUR SEGMENTATION - DISSERTATION EXPERIMENTS")
    print("Deep Learning-Based Brain Tumour Segmentation from MRI:")
    print("A Comparative Study of U-Net and Attention U-Net")
    print("with Single- and Multi-Modal Input")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    trained_models = None

    if run_all or args.preprocess:
        run_preprocessing()

    if run_all or args.train:
        trained_models = run_training()

    if run_all or args.evaluate:
        run_evaluation(trained_models)

    if run_all or args.visualize:
        run_visualization(trained_models)

    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("=" * 60)
    print(f"Results saved in: outputs/results/")
    print(f"Figures saved in: outputs/figures/")
    print(f"Checkpoints in:   outputs/checkpoints/")


if __name__ == "__main__":
    main()
