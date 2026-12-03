
import torch


REGION_NAMES = ["WT", "TC", "ET"]


@torch.no_grad()
def calculate_dice_scores(logits, targets, threshold=0.5, smooth=1e-5):
    """
    Calculate binary Dice scores for WT, TC and ET.

    Args:
        logits:  Model output (B, 3, D, H, W)
        targets: Ground truth (B, 3, D, H, W)

    Returns:
        Tensor containing mean Dice for WT, TC and ET.
    """

    probabilities = torch.sigmoid(logits)
    predictions = probabilities >= threshold
    targets = targets >= 0.5

    # Calculate separately for each patient and region.
    dimensions = (2, 3, 4)

    intersection = (
        predictions & targets
    ).sum(dim=dimensions).float()

    pred_sum = predictions.sum(dim=dimensions).float()
    target_sum = targets.sum(dim=dimensions).float()

    denominator = pred_sum + target_sum

    dice = (
        2.0 * intersection + smooth
    ) / (
        denominator + smooth
    )

    # If both prediction and target are empty, Dice is 1.
    dice = torch.where(
        denominator == 0,
        torch.ones_like(dice),
        dice
    )

    # Average over patients, leaving three region scores.
    return dice.mean(dim=0)
