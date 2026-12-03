
from pathlib import Path
import sys
import csv
import random
import argparse
import itertools

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset import BraTSDataset
from src.models.unet3d import UNet3D
from src.models.modality_prompt import (
    CrossModalityPromptBank,
    MODALITIES,
)
from src.models.reliability_fusion import ReliabilityAwareSegmenter


# ============================================================
# 2. ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Ablation: MC-Prompt fusion without reliability supervision"
)

parser.add_argument("--smoke-test", action="store_true")
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--no-resume", action="store_true")

args = parser.parse_args()

if args.epochs < 1:
    raise ValueError("--epochs must be at least 1")


# ============================================================
# 3. EXPERIMENT CONFIGURATION
# ============================================================

SEED = 42

EPOCHS = 1 if args.smoke_test else args.epochs

BATCH_SIZE = 1
PATCH_SIZE = 128
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

MAX_TRAIN_BATCHES = 2 if args.smoke_test else None
MAX_VAL_BATCHES = 1 if args.smoke_test else None

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ALL_COMBINATIONS = [
    combo
    for count in range(1, 5)
    for combo in itertools.combinations(range(4), count)
]

COMBINATION_NAMES = [
    "+".join(MODALITIES[i] for i in combo)
    for combo in ALL_COMBINATIONS
]

assert len(ALL_COMBINATIONS) == 15


# ============================================================
# 4. SEPARATE OUTPUT DIRECTORIES
# ============================================================

if args.smoke_test:
    CKPT_DIR = ROOT / "checkpoints/ablation/without_reliability_smoke"
    RESULT_DIR = ROOT / "results/ablation/without_reliability_smoke"
else:
    CKPT_DIR = ROOT / "checkpoints/ablation/without_reliability"
    RESULT_DIR = ROOT / "results/ablation/without_reliability"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BEST_PATH = CKPT_DIR / "best.pth"
LATEST_PATH = CKPT_DIR / "latest.pth"
HISTORY_PATH = RESULT_DIR / "training_history.csv"


# ============================================================
# 5. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 70)
print("ABLATION: MC-PROMPT WITHOUT RELIABILITY SUPERVISION")
print("=" * 70)

print("Project root:", ROOT)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Epochs:", EPOCHS)
print("Patch size:", PATCH_SIZE)
print("Modality combinations:", len(ALL_COMBINATIONS))
print("Checkpoint directory:", CKPT_DIR)
print("Result directory:", RESULT_DIR)


# ============================================================
# 6. DATASETS
# ============================================================

train_ds = BraTSDataset(
    root_dir=str(ROOT / "data/processed"),
    split="train",
    patch_size=PATCH_SIZE,
    tumor_patch_probability=0.8,
    training=True,
)

val_ds = BraTSDataset(
    root_dir=str(ROOT / "data/processed"),
    split="val",
    patch_size=PATCH_SIZE,
    tumor_patch_probability=0.0,
    training=False,
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
)

val_loader = DataLoader(
    val_ds,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda"),
)

print("Training patients:", len(train_ds))
print("Validation patients:", len(val_ds))


# ============================================================
# 7. LOAD STAGE 1 BACKBONE AND STAGE 2 PROMPTS
# ============================================================

def load_model():

    backbone_path = (
        ROOT / "checkpoints/mc_prompt/backbone/best.pth"
    )

    prompt_path = (
        ROOT / "checkpoints/mc_prompt/stage2/best.pth"
    )

    if not backbone_path.exists():
        raise FileNotFoundError(backbone_path)

    if not prompt_path.exists():
        raise FileNotFoundError(prompt_path)

    print("\nLoading Stage 1 backbone...")

    backbone = UNet3D(
        in_channels=4,
        out_channels=3,
    )

    backbone_checkpoint = torch.load(
        backbone_path,
        map_location="cpu",
        weights_only=False,
    )

    backbone.load_state_dict(
        backbone_checkpoint["model_state_dict"],
        strict=True,
    )

    print("Stage 1 backbone loaded.")

    print("\nLoading Stage 2 prompt bank...")

    prompts = CrossModalityPromptBank()

    prompt_checkpoint = torch.load(
        prompt_path,
        map_location="cpu",
        weights_only=False,
    )

    prompts.load_state_dict(
        prompt_checkpoint["prompt_state_dict"],
        strict=True,
    )

    print("Stage 2 prompt bank loaded.")

    model = ReliabilityAwareSegmenter(
        backbone,
        prompts,
    )

    # The reliability head is not used in this ablation.
    # Freeze it so that it receives no gradients.
    if not hasattr(model, "reliability_head"):
        raise AttributeError(
            "Expected model.reliability_head was not found. "
            "Check reliability_fusion.py before training."
        )

    for parameter in model.reliability_head.parameters():
        parameter.requires_grad = False

    model = model.to(DEVICE)

    return model


model = load_model()


# ============================================================
# 8. OPTIMIZER AND SCHEDULER
# ============================================================

trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

if not trainable_parameters:
    raise RuntimeError("No trainable parameters found.")

print(
    "\nTrainable parameters:",
    sum(p.numel() for p in trainable_parameters),
)

print(
    "Reliability-head trainable parameters:",
    sum(
        p.numel()
        for p in model.reliability_head.parameters()
        if p.requires_grad
    ),
)

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5,
)


# ============================================================
# 9. RANDOM MODALITY COMBINATION
# ============================================================

def sample_mask(batch_size):

    masks = torch.zeros(
        batch_size,
        4,
        dtype=torch.float32,
        device=DEVICE,
    )

    for b in range(batch_size):
        selected = random.choice(ALL_COMBINATIONS)
        masks[b, list(selected)] = 1.0

    return masks


# ============================================================
# 10. SEGMENTATION LOSS ONLY
# ============================================================

def dice_loss(logits, target, eps=1e-6):

    probabilities = torch.sigmoid(logits)

    dimensions = (0, 2, 3, 4)

    intersection = (
        probabilities * target
    ).sum(dimensions)

    denominator = (
        probabilities.sum(dimensions)
        + target.sum(dimensions)
    )

    dice = (
        2.0 * intersection + eps
    ) / (
        denominator + eps
    )

    return 1.0 - dice.mean()


def segmentation_loss(logits, target):

    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
    )

    d_loss = dice_loss(
        logits,
        target,
    )

    return bce + d_loss


def segmentation_dice(logits, target, eps=1e-6):

    prediction = torch.sigmoid(logits) > 0.5
    truth = target > 0.5

    dimensions = (0, 2, 3, 4)

    intersection = (
        prediction & truth
    ).float().sum(dimensions)

    denominator = (
        prediction.float().sum(dimensions)
        + truth.float().sum(dimensions)
    )

    dice = (
        2.0 * intersection + eps
    ) / (
        denominator + eps
    )

    return dice.mean().item()


# ============================================================
# 11. VALIDATION ON ALL 15 COMBINATIONS
# ============================================================

def run_validation():

    model.eval()

    combination_dices = {
        name: [] for name in COMBINATION_NAMES
    }

    combination_losses = {
        name: [] for name in COMBINATION_NAMES
    }

    with torch.inference_mode():

        for batch_index, batch in enumerate(val_loader):

            if (
                MAX_VAL_BATCHES is not None
                and batch_index >= MAX_VAL_BATCHES
            ):
                break

            image = batch["image"].to(
                DEVICE,
                non_blocking=True,
            )

            target = batch["mask"].to(
                DEVICE,
                non_blocking=True,
            )

            for combo_index, combo in enumerate(ALL_COMBINATIONS):

                mask = torch.zeros(
                    image.shape[0],
                    4,
                    dtype=torch.float32,
                    device=DEVICE,
                )

                mask[:, list(combo)] = 1.0

                masked_image = (
                    image * mask[:, :, None, None, None]
                )

                output = model(
                    masked_image,
                    mask,
                )

                logits = output["segmentation_logits"]

                loss = segmentation_loss(
                    logits,
                    target,
                )

                dice = segmentation_dice(
                    logits,
                    target,
                )

                name = COMBINATION_NAMES[combo_index]

                combination_losses[name].append(loss.item())
                combination_dices[name].append(dice)

    dice_by_combination = {
        name: float(np.mean(values))
        for name, values in combination_dices.items()
        if values
    }

    loss_by_combination = {
        name: float(np.mean(values))
        for name, values in combination_losses.items()
        if values
    }

    if len(dice_by_combination) != 15:
        raise RuntimeError(
            "Validation did not evaluate all 15 combinations."
        )

    mean_dice = float(
        np.mean(list(dice_by_combination.values()))
    )

    mean_loss = float(
        np.mean(list(loss_by_combination.values()))
    )

    return (
        mean_loss,
        mean_dice,
        dice_by_combination,
        loss_by_combination,
    )


# ============================================================
# 12. CSV HISTORY
# ============================================================

CSV_COLUMNS = [
    "epoch",
    "train_segmentation_loss",
    "val_segmentation_loss",
    "val_mean_dice",
]

for name in COMBINATION_NAMES:
    CSV_COLUMNS.append(
        "dice_" + name.replace("+", "_")
    )


def write_history(
    epoch,
    train_loss,
    val_loss,
    val_mean_dice,
    dice_by_combination,
):

    needs_header = (
        not HISTORY_PATH.exists()
        or HISTORY_PATH.stat().st_size == 0
    )

    row = {
        "epoch": epoch,
        "train_segmentation_loss": train_loss,
        "val_segmentation_loss": val_loss,
        "val_mean_dice": val_mean_dice,
    }

    for name in COMBINATION_NAMES:
        column = "dice_" + name.replace("+", "_")
        row[column] = dice_by_combination.get(name, "")

    with open(
        HISTORY_PATH,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_COLUMNS,
        )

        if needs_header:
            writer.writeheader()

        writer.writerow(row)


# ============================================================
# 13. RESUME SUPPORT
# ============================================================

best_val_dice = -1.0
start_epoch = 1

if (
    not args.smoke_test
    and not args.no_resume
    and LATEST_PATH.exists()
):

    print("\nExisting ablation checkpoint found. Resuming...")

    checkpoint = torch.load(
        LATEST_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1
    best_val_dice = checkpoint["best_val_dice"]

    print("Resuming from epoch:", start_epoch)

elif args.no_resume:

    print("\nStarting a fresh ablation run.")

elif not args.smoke_test:

    print("\nNo previous ablation checkpoint found.")


# ============================================================
# 14. TRAINING LOOP
# ============================================================

for epoch in range(start_epoch, EPOCHS + 1):

    model.train()

    training_losses = []

    print("\n" + "=" * 70)
    print(f"ABLATION EPOCH {epoch}/{EPOCHS}")
    print("=" * 70)

    for batch_index, batch in enumerate(train_loader):

        if (
            MAX_TRAIN_BATCHES is not None
            and batch_index >= MAX_TRAIN_BATCHES
        ):
            break

        image = batch["image"].to(
            DEVICE,
            non_blocking=True,
        )

        target = batch["mask"].to(
            DEVICE,
            non_blocking=True,
        )

        modality_mask = sample_mask(
            image.shape[0]
        )

        masked_image = (
            image * modality_mask[:, :, None, None, None]
        )

        optimizer.zero_grad(set_to_none=True)

        output = model(
            masked_image,
            modality_mask,
        )

        logits = output["segmentation_logits"]

        # IMPORTANT:
        # No reliability loss is calculated or added.
        loss = segmentation_loss(
            logits,
            target,
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0,
        )

        optimizer.step()

        training_losses.append(loss.item())

        if (batch_index + 1) % 10 == 0:
            print(
                f"Epoch {epoch} | "
                f"Batch {batch_index + 1}/{len(train_loader)} | "
                f"Segmentation loss: {loss.item():.5f}"
            )

    if not training_losses:
        raise RuntimeError("No training batches were processed.")

    average_train_loss = float(
        np.mean(training_losses)
    )

    (
        validation_loss,
        validation_mean_dice,
        dice_by_combination,
        loss_by_combination,
    ) = run_validation()

    scheduler.step(validation_mean_dice)

    print("\nVALIDATION SUMMARY")
    print("-" * 50)
    print("Training segmentation loss:", round(average_train_loss, 5))
    print("Validation segmentation loss:", round(validation_loss, 5))
    print("Validation mean Dice:", round(validation_mean_dice, 5))
    print("Learning rate:", optimizer.param_groups[0]["lr"])

    print("\nDice by modality combination:")

    for name in COMBINATION_NAMES:
        print(
            f"{name:25s}: {dice_by_combination[name]:.5f}"
        )

    write_history(
        epoch,
        average_train_loss,
        validation_loss,
        validation_mean_dice,
        dice_by_combination,
    )

    is_best = validation_mean_dice > best_val_dice

    if is_best:
        best_val_dice = validation_mean_dice

    checkpoint_state = {
        "experiment": "MC-Prompt without reliability supervision",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_dice": best_val_dice,
        "current_val_dice": validation_mean_dice,
        "val_dice_by_combination": dice_by_combination,
        "val_loss_by_combination": loss_by_combination,
        "modalities": MODALITIES,
        "validation_combinations": COMBINATION_NAMES,
        "reliability_loss_used": False,
        "seed": SEED,
    }

    torch.save(
        checkpoint_state,
        LATEST_PATH,
    )

    print("\nLatest ablation checkpoint saved.")

    if is_best:
        torch.save(
            checkpoint_state,
            BEST_PATH,
        )
        print("New best ablation checkpoint saved.")

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# 15. FINISH
# ============================================================

print("\n" + "=" * 70)
print("ABLATION TRAINING FINISHED")
print("=" * 70)

print("Best validation mean Dice:", best_val_dice)
print("Best checkpoint:", BEST_PATH)
print("Latest checkpoint:", LATEST_PATH)
print("Training history:", HISTORY_PATH)
print("Reliability supervision: DISABLED")
