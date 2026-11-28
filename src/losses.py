"""
Loss functions for brain tumour segmentation.

Implements a combined Dice Loss + Cross-Entropy Loss as described in the
project proposal (Milletari et al., 2016).

The combined loss addresses class imbalance inherent in brain tumour
segmentation where background pixels vastly outnumber tumour pixels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DICE_WEIGHT, CE_WEIGHT, NUM_CLASSES


class DiceLoss(nn.Module):
    """
    Multi-class Dice Loss.

    Computes the Dice loss per class (excluding background optionally)
    and returns the mean across classes.

    Reference:
      Milletari, F., Navab, N. and Ahmadi, S.-A. (2016)
      'V-Net: Fully convolutional neural networks for volumetric
       medical image segmentation', 3DV 2016, pp. 565-571.
    """

    def __init__(self, num_classes=NUM_CLASSES, smooth=1e-5, include_background=False):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.include_background = include_background

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W) raw model output
            targets: (B, H, W) integer class labels
        Returns:
            Scalar Dice loss
        """
        probs = F.softmax(logits, dim=1)  # (B, C, H, W)

        # One-hot encode targets -> (B, C, H, W)
        targets_onehot = F.one_hot(targets, self.num_classes)  # (B, H, W, C)
        targets_onehot = targets_onehot.permute(0, 3, 1, 2).float()  # (B, C, H, W)

        start_class = 0 if self.include_background else 1
        dice_scores = []

        for c in range(start_class, self.num_classes):
            pred_c = probs[:, c]           # (B, H, W)
            target_c = targets_onehot[:, c]  # (B, H, W)

            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()

            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice)

        mean_dice = torch.stack(dice_scores).mean()
        return 1.0 - mean_dice


class CombinedLoss(nn.Module):
    """
    Combined Dice Loss + Cross-Entropy Loss.

    Loss = dice_weight * DiceLoss + ce_weight * CrossEntropyLoss

    This combination leverages the region-based optimisation of Dice Loss
    (handles class imbalance) with the pixel-wise optimisation of
    Cross-Entropy (provides stable gradients).
    """

    def __init__(self, dice_weight=DICE_WEIGHT, ce_weight=CE_WEIGHT,
                 num_classes=NUM_CLASSES):
        super().__init__()
        self.dice_loss = DiceLoss(num_classes=num_classes)
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W) raw model output
            targets: (B, H, W) integer class labels
        Returns:
            Scalar combined loss
        """
        d_loss = self.dice_loss(logits, targets)
        c_loss = self.ce_loss(logits, targets)
        return self.dice_weight * d_loss + self.ce_weight * c_loss


if __name__ == "__main__":
    # Quick test
    logits = torch.randn(2, 4, 128, 128)
    targets = torch.randint(0, 4, (2, 128, 128))
    loss_fn = CombinedLoss()
    loss = loss_fn(logits, targets)
    print(f"Combined loss: {loss.item():.4f}")
