
import torch
import torch.nn as nn


class DiceBCELoss(nn.Module):
    """
    Combined Dice and Binary Cross-Entropy loss
    for multi-label brain tumor segmentation.

    Channels:
        0 = WT
        1 = TC
        2 = ET
    """

    def __init__(self, dice_weight=0.5, bce_weight=0.5, smooth=1e-5):
        super().__init__()

        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth

        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):

        # BCE works directly with raw logits.
        bce_loss = self.bce(logits, targets)

        # Convert logits into probabilities for Dice calculation.
        probabilities = torch.sigmoid(logits)

        # Sum over depth, height and width.
        dimensions = (2, 3, 4)

        intersection = (
            probabilities * targets
        ).sum(dim=dimensions)

        denominator = (
            probabilities.sum(dim=dimensions)
            + targets.sum(dim=dimensions)
        )

        dice_score = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        dice_loss = 1.0 - dice_score.mean()

        total_loss = (
            self.dice_weight * dice_loss
            + self.bce_weight * bce_loss
        )

        return total_loss, dice_loss.detach(), bce_loss.detach()
