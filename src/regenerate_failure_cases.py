"""
Regenerate Figure 4.6: the failure case analysed in Section 4.10.

The original `plot_failure_cases()` showed the six lowest-Dice SLICES for one
model. Those slices came from patients 058, 219 and 279, none of which Section
4.10 discusses, and all scored Dice(WT) = 0.000 -- a slice-level quantity that
does not correspond to anything in Table 4.6, whose minimum is patient-level.

Section 4.10 analyses patient BraTS20_Training_333, whose tumour core occupies
94% of the lesion. This figure shows that patient across all four
configurations, so the text and the figure describe the same case.

Slice selection is deterministic and based on the ground-truth annotation
alone -- the slices with the largest annotated tumour core, where the
mischaracterisation described in the text is visible. No prediction is
inspected during selection.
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

PATIENT = "BraTS20_Training_333"
N_SLICES = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL_COLOURS = {0: [0, 0, 0], 1: [255, 0, 0], 2: [0, 255, 0], 3: [255, 255, 0]}
LABEL_NAMES = {1: "NCR/NET", 2: "Oedema", 3: "Enhancing"}


def colourise(m):
    rgb = np.zeros((*m.shape, 3), dtype=np.uint8)
    for k, c in LABEL_COLOURS.items():
        rgb[m == k] = c
    return rgb


def main():
    flair = pickle.load(open(os.path.join(PROCESSED_DATA_DIR, "flair", "test.pkl"), "rb"))
    both = pickle.load(open(os.path.join(PROCESSED_DATA_DIR, "flair_t1ce", "test.pkl"), "rb"))
    assert all(a["patient_id"] == b["patient_id"] for a, b in zip(flair, both))

    idx = [i for i, s in enumerate(both) if s["patient_id"] == PATIENT]
    tc_area = [(i, int(((both[i]["mask"] == 1) | (both[i]["mask"] == 3)).sum())) for i in idx]
    chosen = [i for i, _ in sorted(tc_area, key=lambda x: -x[1])[:N_SLICES]]
    chosen.sort()

    print("Patient %s: %d test slices" % (PATIENT, len(idx)))
    print("Selected (largest annotated tumour core; no prediction inspected):")
    for i in chosen:
        m = both[i]["mask"]
        print("   idx %-5d  NCR/NET %5d  oedema %5d  enhancing %5d  -> TC %5d"
              % (i, (m == 1).sum(), (m == 2).sum(), (m == 3).sum(),
                 ((m == 1) | (m == 3)).sum()))

    SPECS = [("unet_flair", UNet, 1), ("attunet_flair", AttentionUNet, 1),
             ("unet_flair_t1ce", UNet, 2), ("attunet_flair_t1ce", AttentionUNet, 2)]
    nets = {}
    for n, cls, ch in SPECS:
        net = cls(in_channels=ch, num_classes=NUM_CLASSES, base_filters=BASE_FILTERS).to(DEVICE)
        ck = torch.load(os.path.join(CHECKPOINT_DIR, n + "_best.pth"),
                        map_location=DEVICE, weights_only=False)
        net.load_state_dict(ck["model_state_dict"] if "model_state_dict" in ck else ck)
        net.eval()
        nets[n] = net

    preds = {}
    with torch.no_grad():
        for i in chosen:
            x1 = torch.from_numpy(flair[i]["image"].transpose(2, 0, 1)).float()[None].to(DEVICE)
            x2 = torch.from_numpy(both[i]["image"].transpose(2, 0, 1)).float()[None].to(DEVICE)
            for n, _, ch in SPECS:
                preds[(i, n)] = torch.argmax(nets[n](x1 if ch == 1 else x2), 1)[0].cpu().numpy()

    COLS = ["MRI (FLAIR)", "MRI (T1ce)", "Ground truth",
            "U-Net\n(FLAIR)", "Attention U-Net\n(FLAIR)",
            "U-Net\n(FLAIR + T1ce)", "Attention U-Net\n(FLAIR + T1ce)"]
    fig, axes = plt.subplots(N_SLICES, 7, figsize=(19, 2.9 * N_SLICES))
    for r, i in enumerate(chosen):
        panels = [(both[i]["image"][:, :, 0], "gray"), (both[i]["image"][:, :, 1], "gray"),
                  (colourise(both[i]["mask"]), None)] + \
                 [(colourise(preds[(i, n)]), None) for n, _, _ in SPECS]
        for c, (img, cm) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=cm) if cm else ax.imshow(img)
            ax.axis("off")
            if r == 0:
                ax.set_title(COLS[c], fontsize=11)
        axes[r, 0].text(-0.06, 0.5, "Slice %d" % (r + 1), transform=axes[r, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=10)

    handles = [mpatches.Patch(color=np.array(LABEL_COLOURS[k]) / 255.0, label=LABEL_NAMES[k])
               for k in (1, 2, 3)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=11,
               frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Patient %s" % PATIENT.replace("BraTS20_Training_", "BraTS20 Training "),
                 fontsize=13, y=1.0)
    plt.tight_layout(rect=[0.01, 0.035, 1, 0.99])
    out = os.path.join(FIGURES_DIR, "failure_case_333.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()

    print("\nPIXEL COUNTS  (annotated -> predicted)")
    for r, i in enumerate(chosen):
        g = both[i]["mask"]
        print("  Slice %d" % (r + 1))
        for k in (1, 2, 3):
            print("     %-9s %6d | %s" % (LABEL_NAMES[k], (g == k).sum(),
                  "  ".join("%-6d" % (preds[(i, n)] == k).sum() for n, _, _ in SPECS)))
    print("\nsaved: " + out)


if __name__ == "__main__":
    main()
