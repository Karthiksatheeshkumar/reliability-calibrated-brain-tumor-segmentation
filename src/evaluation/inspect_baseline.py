
import csv
from pathlib import Path

import torch


HISTORY_PATH = Path(
    "results/baseline/training_history_full_volume.csv"
)

CHECKPOINT_PATH = Path(
    "checkpoints/baseline/best.pth"
)


def main():

    print("=" * 60)
    print("BASELINE TRAINING ANALYSIS")
    print("=" * 60)

    if not HISTORY_PATH.exists():
        raise FileNotFoundError(HISTORY_PATH)

    with open(HISTORY_PATH, newline="") as file:
        rows = list(csv.DictReader(file))

    # Keep only epochs where full-volume validation occurred.
    validated_rows = [
        row for row in rows
        if row["val_mean_dice"].strip() != ""
    ]

    if not validated_rows:
        raise RuntimeError(
            "No full-volume validation records found."
        )

    best_row = max(
        validated_rows,
        key=lambda row: float(row["val_mean_dice"])
    )

    print("\nBEST FULL-VOLUME VALIDATION RESULT")
    print("-" * 60)

    print("Epoch:", best_row["epoch"])
    print("WT Dice:", best_row["val_wt_dice"])
    print("TC Dice:", best_row["val_tc_dice"])
    print("ET Dice:", best_row["val_et_dice"])
    print("Mean Dice:", best_row["val_mean_dice"])

    print("\nTRAINING LOSS AT BEST VALIDATION EPOCH")
    print("-" * 60)

    print("Training loss:", best_row["train_loss"])
    print("Dice loss:", best_row["train_dice_loss"])
    print("BCE loss:", best_row["train_bce_loss"])

    print("\nLAST FIVE VALIDATION RESULTS")
    print("-" * 60)

    for row in validated_rows[-5:]:
        print(
            f"Epoch {row['epoch']:>3} | "
            f"WT {float(row['val_wt_dice']):.4f} | "
            f"TC {float(row['val_tc_dice']):.4f} | "
            f"ET {float(row['val_et_dice']):.4f} | "
            f"Mean {float(row['val_mean_dice']):.4f}"
        )

    print("\nCHECKPOINT INFORMATION")
    print("-" * 60)

    if CHECKPOINT_PATH.exists():

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=False
        )

        print("Checkpoint epoch:", checkpoint["epoch"])
        print(
            "Checkpoint best Dice:",
            checkpoint["best_validation_dice"]
        )

    else:
        print("Best checkpoint not found.")

    print("\nTotal training records:", len(rows))
    print("Full-volume validation records:", len(validated_rows))

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
