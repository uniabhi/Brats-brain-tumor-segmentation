"""
Regenerate the qualitative comparison figure for Section 4.9.

The original `plot_qualitative_results()` displayed the first eight slices
returned by the test DataLoader. Those slices happened to contain oedema
only, so the figure could not illustrate the internal-structure differences
the section discusses, and it showed only the FLAIR channel even for the
multi-modal models.

Slice selection here is deterministic and based solely on the CONTENT of the
ground-truth mask -- never on model performance:

  1. keep test slices whose ground truth contains all three sub-regions
     (NCR/NET, oedema and enhancing tumour) with at least MIN_ET enhancing
     pixels, so the enhancing region is visible at figure scale;
  2. take the FIRST such slice from each of the first N distinct test
     patients, in dataset order.

No prediction is inspected at any point during selection.
"""

import os
import pickle
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (PROCESSED_DATA_DIR, CHECKPOINT_DIR, FIGURES_DIR,
                    NUM_CLASSES, BASE_FILTERS)
from models.unet import UNet
from models.attention_unet import AttentionUNet

N_PATIENTS = 6
MIN_ET = 50          # same threshold the pipeline already uses for slice retention
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LABEL_COLOURS = {0: [0, 0, 0], 1: [255, 0, 0], 2: [0, 255, 0], 3: [255, 255, 0]}
LABEL_NAMES = {1: "NCR/NET", 2: "Oedema", 3: "Enhancing"}


def colourise(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for k, c in LABEL_COLOURS.items():
        rgb[mask == k] = c
    return rgb


def main():
    flair = pickle.load(open(os.path.join(PROCESSED_DATA_DIR, "flair", "test.pkl"), "rb"))
    both = pickle.load(open(os.path.join(PROCESSED_DATA_DIR, "flair_t1ce", "test.pkl"), "rb"))
    assert len(flair) == len(both)
    assert all(a["patient_id"] == b["patient_id"] for a, b in zip(flair, both)), \
        "the two modality datasets are not index-aligned"

    # ---- content-based, deterministic selection -------------------------
    chosen, seen = [], set()
    for i, s in enumerate(both):
        m = s["mask"]
        if not {1, 2, 3} <= set(np.unique(m).tolist()):
            continue
        if (m == 3).sum() < MIN_ET:
            continue
        pid = s["patient_id"]
        if pid in seen:
            continue
        seen.add(pid)
        chosen.append(i)
        if len(chosen) == N_PATIENTS:
            break

    print("Selected slices (content-based, no prediction inspected):")
    for i in chosen:
        m = both[i]["mask"]
        print("   idx %-5d %-22s  NCR/NET %4d  oedema %5d  enhancing %4d"
              % (i, both[i]["patient_id"], (m == 1).sum(), (m == 2).sum(), (m == 3).sum()))

    # ---- load the four trained models -----------------------------------
    SPECS = [("unet_flair", UNet, 1), ("attunet_flair", AttentionUNet, 1),
             ("unet_flair_t1ce", UNet, 2), ("attunet_flair_t1ce", AttentionUNet, 2)]
    models = {}
    for name, cls, ch in SPECS:
        net = cls(in_channels=ch, num_classes=NUM_CLASSES,
                  base_filters=BASE_FILTERS).to(DEVICE)
        ckpt = torch.load(os.path.join(CHECKPOINT_DIR, name + "_best.pth"),
                          map_location=DEVICE, weights_only=False)
        net.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        net.eval()
        models[name] = net
        print("loaded " + name)

    # ---- predict ---------------------------------------------------------
    preds = {n: [] for n, _, _ in SPECS}
    with torch.no_grad():
        for i in chosen:
            x1 = torch.from_numpy(flair[i]["image"].transpose(2, 0, 1)).float()[None].to(DEVICE)
            x2 = torch.from_numpy(both[i]["image"].transpose(2, 0, 1)).float()[None].to(DEVICE)
            for name, _, ch in SPECS:
                x = x1 if ch == 1 else x2
                preds[name].append(torch.argmax(models[name](x), dim=1)[0].cpu().numpy())

    # ---- plot ------------------------------------------------------------
    COLS = ["MRI (FLAIR)", "MRI (T1ce)", "Ground truth",
            "U-Net\n(FLAIR)", "Attention U-Net\n(FLAIR)",
            "U-Net\n(FLAIR + T1ce)", "Attention U-Net\n(FLAIR + T1ce)"]
    fig, axes = plt.subplots(N_PATIENTS, 7, figsize=(19, 2.9 * N_PATIENTS))

    for r, i in enumerate(chosen):
        panels = [(both[i]["image"][:, :, 0], "gray"),
                  (both[i]["image"][:, :, 1], "gray"),
                  (colourise(both[i]["mask"]), None),
                  (colourise(preds["unet_flair"][r]), None),
                  (colourise(preds["attunet_flair"][r]), None),
                  (colourise(preds["unet_flair_t1ce"][r]), None),
                  (colourise(preds["attunet_flair_t1ce"][r]), None)]
        for c, (img, cm) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=cm) if cm else ax.imshow(img)
            ax.axis("off")
            if r == 0:
                ax.set_title(COLS[c], fontsize=11)
        axes[r, 0].text(-0.08, 0.5, both[i]["patient_id"].replace("BraTS20_Training_", "Patient "),
                        transform=axes[r, 0].transAxes, rotation=90,
                        va="center", ha="center", fontsize=9)

    handles = [mpatches.Patch(color=np.array(LABEL_COLOURS[k]) / 255.0, label=LABEL_NAMES[k])
               for k in (1, 2, 3)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=11,
               frameon=True, bbox_to_anchor=(0.5, 0.005))
    plt.tight_layout(rect=[0.01, 0.035, 1, 1])
    out = os.path.join(FIGURES_DIR, "qualitative_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print("\nsaved: " + out)


if __name__ == "__main__":
    main()
