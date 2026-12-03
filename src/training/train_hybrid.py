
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
# 1. PROJECT PATH AND IMPORTS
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
from src.models.hybrid_reliability_fusion import (
    HybridReliabilityAwareSegmenter,
)


# ============================================================
# 2. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Train the hybrid reliability-aware segmentation model."
)

parser.add_argument(
    "--smoke-test",
    action="store_true",
    help="Run a short integration test before full training.",
)

parser.add_argument(
    "--epochs",
    type=int,
    default=40,
    help="Number of full training epochs.",
)

parser.add_argument(
    "--no-resume",
    action="store_true",
    help="Start a fresh run instead of resuming a hybrid checkpoint.",
)

args = parser.parse_args()

if args.epochs < 1:
    raise ValueError("--epochs must be at least 1.")


# ============================================================
# 3. CONFIGURATION
# ============================================================

SEED = 42

EPOCHS = 1 if args.smoke_test else args.epochs

BATCH_SIZE = 1
PATCH_SIZE = 128

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

RELIABILITY_LOSS_WEIGHT = 0.2

MAX_TRAIN_BATCHES = 2 if args.smoke_test else None
MAX_VAL_BATCHES = 1 if args.smoke_test else None

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# All 15 non-empty modality combinations.
ALL_COMBINATIONS = [
    combo
    for count in range(1, 5)
    for combo in itertools.combinations(range(4), count)
]

# The 14 combinations with at least one missing modality.
MISSING_COMBINATIONS = [
    combo
    for combo in ALL_COMBINATIONS
    if len(combo) < 4
]

COMBINATION_NAMES = [
    "+".join(MODALITIES[i] for i in combo)
    for combo in ALL_COMBINATIONS
]

assert len(ALL_COMBINATIONS) == 15
assert len(MISSING_COMBINATIONS) == 14


# ============================================================
# 4. OUTPUT DIRECTORIES
# ============================================================

if args.smoke_test:
    CKPT_DIR = ROOT / "checkpoints/mc_prompt/hybrid_smoke"
    RESULT_DIR = ROOT / "results/mc_prompt/hybrid_smoke"
else:
    CKPT_DIR = ROOT / "checkpoints/mc_prompt/hybrid"
    RESULT_DIR = ROOT / "results/mc_prompt/hybrid"

CKPT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BEST_PATH = CKPT_DIR / "best.pth"
LATEST_PATH = CKPT_DIR / "latest.pth"

HISTORY_PATH = RESULT_DIR / "hybrid_history.csv"


# ============================================================
# 5. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 70)
print("HYBRID RELIABILITY-AWARE SEGMENTATION TRAINING")
print("=" * 70)

print("Project root:", ROOT)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Epochs:", EPOCHS)
print("Patch size:", PATCH_SIZE)
print("Full-modality pathway: approximately 50% of batches")
print("Missing-modality pathway: approximately 50% of batches")
print("Validation combinations:", len(ALL_COMBINATIONS))


# ============================================================
# 6. LOAD DATASETS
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
        raise FileNotFoundError(
            f"Stage 1 checkpoint not found: {backbone_path}"
        )

    if not prompt_path.exists():
        raise FileNotFoundError(
            f"Stage 2 checkpoint not found: {prompt_path}"
        )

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

    if "prompt_state_dict" not in prompt_checkpoint:
        raise KeyError(
            "Stage 2 checkpoint does not contain "
            "'prompt_state_dict'."
        )

    prompts.load_state_dict(
        prompt_checkpoint["prompt_state_dict"],
        strict=True,
    )

    print("Stage 2 prompt bank loaded.")

    model = HybridReliabilityAwareSegmenter(
        backbone,
        prompts,
    )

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

trainable_count = sum(
    parameter.numel()
    for parameter in trainable_parameters
)

print("\nTrainable parameters:", trainable_count)

if trainable_count == 0:
    raise RuntimeError("The hybrid model has no trainable parameters.")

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
# 9. TRAINING MODALITY MASK GENERATION
# ============================================================

def make_mask(batch_size, combo):

    mask = torch.zeros(
        batch_size,
        4,
        dtype=torch.float32,
        device=DEVICE,
    )

    mask[:, list(combo)] = 1.0

    return mask


def choose_training_combination(epoch, batch_index):

    """
    Alternate between the two pathways.

    One batch:
        All four modalities.

    Next batch:
        A randomly selected missing-modality combination.

    This produces approximately balanced pathway exposure.
    """

    use_full_pathway = (
        (epoch + batch_index) % 2 == 0
    )

    if use_full_pathway:
        return (0, 1, 2, 3), "joint_four_modality"

    combo = random.choice(MISSING_COMBINATIONS)

    return combo, "mc_prompt_feature_completion"


# ============================================================
# 10. LOSS FUNCTIONS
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


def reliability_target(segmentation_logits, target):

    """
    Per-voxel correctness fraction across WT, TC and ET.
    The target is detached from the segmentation graph.
    """

    with torch.no_grad():

        prediction = (
            torch.sigmoid(segmentation_logits) > 0.5
        )

        truth = target > 0.5

        correct = (
            prediction == truth
        ).float().mean(
            dim=1,
            keepdim=True,
        )

    return correct


def calculate_total_loss(
    segmentation_logits,
    reliability_logits,
    target,
):

    loss_segmentation = (
        F.binary_cross_entropy_with_logits(
            segmentation_logits,
            target,
        )
        + dice_loss(
            segmentation_logits,
            target,
        )
    )

    correct = reliability_target(
        segmentation_logits,
        target,
    )

    loss_reliability = (
        F.binary_cross_entropy_with_logits(
            reliability_logits,
            correct,
        )
    )

    total_loss = (
        loss_segmentation
        + RELIABILITY_LOSS_WEIGHT * loss_reliability
    )

    return (
        total_loss,
        loss_segmentation,
        loss_reliability,
    )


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

            for combo_index, combo in enumerate(
                ALL_COMBINATIONS
            ):

                modality_mask = make_mask(
                    image.shape[0],
                    combo,
                )

                masked_image = (
                    image
                    * modality_mask[:, :, None, None, None]
                )

                output = model(
                    masked_image,
                    modality_mask,
                )

                segmentation_logits = (
                    output["segmentation_logits"]
                )

                reliability_logits = (
                    output["reliability_logits"]
                )

                loss, _, _ = calculate_total_loss(
                    segmentation_logits,
                    reliability_logits,
                    target,
                )

                dice = segmentation_dice(
                    segmentation_logits,
                    target,
                )

                name = COMBINATION_NAMES[combo_index]

                combination_losses[name].append(
                    loss.item()
                )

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
            "Validation did not produce results "
            "for all 15 modality combinations."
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
    "train_loss",
    "val_loss",
    "val_mean_dice",
    "full_pathway_batches",
    "missing_pathway_batches",
]

for name in COMBINATION_NAMES:
    safe_name = name.replace("+", "_")
    CSV_COLUMNS.append("dice_" + safe_name)


def write_history(
    epoch,
    train_loss,
    val_loss,
    val_mean_dice,
    dice_by_combination,
    full_batches,
    missing_batches,
):

    file_exists = HISTORY_PATH.exists()

    needs_header = (
        not file_exists
        or HISTORY_PATH.stat().st_size == 0
    )

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_mean_dice": val_mean_dice,
        "full_pathway_batches": full_batches,
        "missing_pathway_batches": missing_batches,
    }

    for name in COMBINATION_NAMES:

        safe_name = name.replace("+", "_")

        row["dice_" + safe_name] = (
            dice_by_combination.get(name, "")
        )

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
# 13. CHECKPOINT RESUME
# ============================================================

best_val_dice = -1.0
start_epoch = 1

if (
    not args.smoke_test
    and not args.no_resume
    and LATEST_PATH.exists()
):

    print("\nExisting hybrid checkpoint found.")
    print("Resuming hybrid training...")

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

    print("\nStarting a fresh hybrid run.")

elif not args.smoke_test:

    print("\nNo previous hybrid checkpoint found.")
    print("Starting from Stage 1 and Stage 2 checkpoints.")


# ============================================================
# 14. TRAINING LOOP
# ============================================================

for epoch in range(start_epoch, EPOCHS + 1):

    model.train()

    training_losses = []

    full_pathway_batches = 0
    missing_pathway_batches = 0

    print("\n" + "=" * 70)
    print(f"HYBRID TRAINING EPOCH {epoch}/{EPOCHS}")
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

        combo, pathway_name = choose_training_combination(
            epoch,
            batch_index,
        )

        modality_mask = make_mask(
            image.shape[0],
            combo,
        )

        # Missing modalities are explicitly zeroed.
        masked_image = (
            image
            * modality_mask[:, :, None, None, None]
        )

        if pathway_name == "joint_four_modality":
            full_pathway_batches += 1
        else:
            missing_pathway_batches += 1

        optimizer.zero_grad(set_to_none=True)

        output = model(
            masked_image,
            modality_mask,
        )

        segmentation_logits = (
            output["segmentation_logits"]
        )

        reliability_logits = (
            output["reliability_logits"]
        )

        loss, loss_seg, loss_rel = calculate_total_loss(
            segmentation_logits,
            reliability_logits,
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
                f"Pathway: {pathway_name} | "
                f"Loss: {loss.item():.5f} | "
                f"Seg: {loss_seg.item():.5f} | "
                f"Reliability: {loss_rel.item():.5f}"
            )

    if not training_losses:
        raise RuntimeError(
            "No training batches were processed."
        )

    average_train_loss = float(
        np.mean(training_losses)
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    (
        validation_loss,
        validation_mean_dice,
        dice_by_combination,
        loss_by_combination,
    ) = run_validation()

    scheduler.step(validation_mean_dice)

    current_lr = optimizer.param_groups[0]["lr"]

    print("\nVALIDATION SUMMARY")
    print("-" * 55)

    print("Training loss:", round(average_train_loss, 5))
    print("Validation loss:", round(validation_loss, 5))
    print(
        "Mean Dice across 15 combinations:",
        round(validation_mean_dice, 5),
    )

    print("Full-modality training batches:", full_pathway_batches)
    print("Missing-modality training batches:", missing_pathway_batches)
    print("Learning rate:", current_lr)

    print("\nDice by modality combination:")

    for name in COMBINATION_NAMES:

        print(
            f"{name:25s}: "
            f"{dice_by_combination[name]:.5f}"
        )

    # --------------------------------------------------------
    # SAVE CSV HISTORY
    # --------------------------------------------------------

    write_history(
        epoch,
        average_train_loss,
        validation_loss,
        validation_mean_dice,
        dice_by_combination,
        full_pathway_batches,
        missing_pathway_batches,
    )

    # --------------------------------------------------------
    # SAVE CHECKPOINT
    # --------------------------------------------------------

    is_best = validation_mean_dice > best_val_dice

    if is_best:
        best_val_dice = validation_mean_dice

    checkpoint_state = {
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
        "training_strategy": (
            "Alternating approximately 50% joint four-modality "
            "and 50% missing-modality batches."
        ),
        "seed": SEED,
    }

    torch.save(
        checkpoint_state,
        LATEST_PATH,
    )

    print("\nLatest hybrid checkpoint saved.")

    if is_best:

        torch.save(
            checkpoint_state,
            BEST_PATH,
        )

        print("New best hybrid checkpoint saved.")

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# 15. FINISH
# ============================================================

print("\n" + "=" * 70)
print("HYBRID TRAINING FINISHED")
print("=" * 70)

print("Best validation mean Dice:", best_val_dice)
print("Best checkpoint:", BEST_PATH)
print("Latest checkpoint:", LATEST_PATH)
print("Training history:", HISTORY_PATH)

print("\nThe hybrid model was trained using:")
print("1. Joint four-modality encoding.")
print("2. MC-Prompt feature completion for missing modalities.")
print("3. Shared segmentation decoder and reliability head.")
print("\nValidation covered all 15 non-empty modality combinations.")
