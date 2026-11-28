"""
Regenerate Figure 4.4: heatmap of Wilcoxon p-values for the Dice comparisons.

The original `plot_statistical_results()` produced correct values but sorted
both axes alphabetically, which reversed the sub-region order used everywhere
else in the chapter (WT, TC, ET), labelled rows with raw experiment
identifiers, printed p-values below 1e-4 as "0.0000", and saturated the colour
scale at 0.10 so that p = 0.14 and p = 0.80 were indistinguishable.

This version reads the same CSV and changes presentation only:
  * columns ordered WT, TC, ET, matching every table in the chapter;
  * rows grouped modality-first, then architecture, with readable labels;
  * cells annotated in scientific notation when p < 0.001;
  * a discrete colour scale keyed to the p = 0.05 decision threshold.
"""

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RESULTS_DIR, FIGURES_DIR

ROWS = [("unet_flair vs unet_flair_t1ce", "Modality effect, U-Net\n(FLAIR vs FLAIR + T1ce)"),
        ("attunet_flair vs attunet_flair_t1ce", "Modality effect, attention U-Net\n(FLAIR vs FLAIR + T1ce)"),
        ("unet_flair vs attunet_flair", "Architecture effect, FLAIR only\n(U-Net vs attention U-Net)"),
        ("unet_flair_t1ce vs attunet_flair_t1ce", "Architecture effect, FLAIR + T1ce\n(U-Net vs attention U-Net)")]
COLS = ["WT", "TC", "ET"]

# Bands chosen around the p = 0.05 decision threshold used throughout.
BOUNDS = [0.0, 1e-4, 0.001, 0.01, 0.05, 1.0]
BAND_LABELS = ["p < 0.0001", "0.0001 - 0.001", "0.001 - 0.01", "0.01 - 0.05", "p > 0.05 (not significant)"]
BAND_COLOURS = ["#08519c", "#3182bd", "#6baed6", "#bdd7e7", "#d9d9d9"]


def fmt(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        return "%.2f x 10$^{%d}$" % (p / 10 ** e, e)
    return "%.4f" % p


def main():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "statistical_comparison.csv"))
    d = df[df.metric == "dice"]

    M = np.zeros((len(ROWS), len(COLS)))
    for i, (comp, _) in enumerate(ROWS):
        for j, r in enumerate(COLS):
            sub = d[(d.comparison == comp) & (d.region == r)]
            assert len(sub) == 1, "missing %s / %s" % (comp, r)
            M[i, j] = sub.p_value.iloc[0]

    cmap = ListedColormap(BAND_COLOURS)
    norm = BoundaryNorm(BOUNDS, cmap.N)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")

    for i in range(len(ROWS)):
        for j in range(len(COLS)):
            p = M[i, j]
            ax.text(j, i, fmt(p), ha="center", va="center", fontsize=11,
                    color="white" if p < 0.001 else "black",
                    fontweight="bold" if p < 0.05 else "normal")

    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(["Whole tumour\n(WT)", "Tumour core\n(TC)", "Enhancing tumour\n(ET)"], fontsize=11)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([lbl for _, lbl in ROWS], fontsize=10)
    ax.set_xticks(np.arange(-0.5, len(COLS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ROWS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    ax.axhline(1.5, color="black", linewidth=2)   # separates modality from architecture

    handles = [mpatches.Patch(facecolor=c, edgecolor="#999999", label=l)
               for c, l in zip(BAND_COLOURS, BAND_LABELS)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=3, fontsize=9, frameon=False)

    ax.set_title("Wilcoxon signed-rank p-values, Dice score\n"
                 "bold = significant at p < 0.05", fontsize=12, pad=12)
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "statistical_heatmap.png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()

    print("Values plotted (verified against statistical_comparison.csv):")
    for i, (comp, _) in enumerate(ROWS):
        print("   %-40s " % comp + "  ".join("%s %-11.4g" % (COLS[j], M[i, j]) for j in range(3)))
    print("\nsaved: " + out)


if __name__ == "__main__":
    main()
