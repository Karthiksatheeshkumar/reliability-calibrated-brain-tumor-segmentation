
from pathlib import Path
import sys
import csv
import random
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# ============================================================
# PROJECT ROOT AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import BraTSDataset
from src.models.unet3d import UNet3D
from src.models.modality_prompt import (
    CrossModalityPromptBank,
    MODALITIES,
    FEATURE_CHANNELS,
)

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 1
PATCH_SIZE = 128
NUM_WORKERS = 0

EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

VALIDATE_EVERY = 5
GRAD_CLIP = 1.0

BACKBONE_CHECKPOINT = (
    PROJECT_ROOT / "checkpoints/mc_prompt/backbone/best.pth"
)

# ============================================================
# COMMAND LINE OPTIONS
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument(
    "--smoke-test",
    action="store_true",
    help="Run a short test without touching full training checkpoints."
)
args = parser.parse_args()

if args.smoke_test:
    EPOCHS = 1
    MAX_TRAIN_BATCHES = 2
    MAX_VAL_BATCHES = 1

    CHECKPOINT_DIR = (
        PROJECT_ROOT / "checkpoints/mc_prompt/stage2_smoke"
    )
    RESULT_DIR = (
        PROJECT_ROOT / "results/mc_prompt/stage2_smoke"
    )
else:
    MAX_TRAIN_BATCHES = None
    MAX_VAL_BATCHES = None

    CHECKPOINT_DIR = (
        PROJECT_ROOT / "checkpoints/mc_prompt/stage2"
    )
    RESULT_DIR = (
        PROJECT_ROOT / "results/mc_prompt/stage2"
    )

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

LATEST_CHECKPOINT = CHECKPOINT_DIR / "latest.pth"
BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pth"
HISTORY_FILE = RESULT_DIR / "feature_history.csv"

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("STAGE 2: CROSS-MODALITY PROMPT TRAINING")
print("=" * 65)

print("Project root:", PROJECT_ROOT)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Modalities:", MODALITIES)
print("Number of modality mappings:", len(MODALITIES) * (len(MODALITIES) - 1))
print("Smoke test:", args.smoke_test)

# ============================================================
# DATASETS
# ============================================================

train_dataset = BraTSDataset(
    root_dir=str(PROJECT_ROOT / "data" / "processed"),
    split="train",
    patch_size=PATCH_SIZE,
    tumor_patch_probability=0.8,
    training=True,
)

val_dataset = BraTSDataset(
    root_dir=str(PROJECT_ROOT / "data" / "processed"),
    split="val",
    patch_size=PATCH_SIZE,
    tumor_patch_probability=0.0,
    training=False,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda"),
)

print("Training patients:", len(train_dataset))
print("Validation patients:", len(val_dataset))

# ============================================================
# LOAD PRETRAINED BACKBONE
# ============================================================

if not BACKBONE_CHECKPOINT.exists():
    raise FileNotFoundError(
        f"Backbone checkpoint not found: {BACKBONE_CHECKPOINT}"
    )

checkpoint = torch.load(
    BACKBONE_CHECKPOINT,
    map_location="cpu",
    weights_only=False,
)

backbone = UNet3D(
    in_channels=4,
    out_channels=3,
)

backbone.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True,
)

backbone = backbone.to(DEVICE)
backbone.eval()

# Freeze all backbone parameters.
for parameter in backbone.parameters():
    parameter.requires_grad = False

print("Pretrained backbone loaded.")
print("Backbone checkpoint epoch:", checkpoint["epoch"])
print(
    "Backbone validation Dice:",
    checkpoint["best_validation_dice"],
)
print("Backbone parameters frozen.")

del checkpoint

# ============================================================
# CREATE PROMPT BANK
# ============================================================

prompt_bank = CrossModalityPromptBank().to(DEVICE)

trainable_parameters = [
    parameter
    for parameter in prompt_bank.parameters()
    if parameter.requires_grad
]

print(
    "Trainable prompt parameters:",
    sum(p.numel() for p in trainable_parameters),
)

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=5,
)

# ============================================================
# DEFINE ALL 12 ORDERED MAPPINGS
# ============================================================

MAPPINGS = [
    (source, target)
    for source in MODALITIES
    for target in MODALITIES
    if source != target
]

assert len(MAPPINGS) == 12

# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_single_modality_features(images):
    """
    Extract frozen backbone features separately for
    FLAIR, T1, T1ce and T2.

    images shape: (B, 4, D, H, W)
    """

    modality_features = {}

    with torch.no_grad():
        for modality_index, modality_name in enumerate(MODALITIES):

            single_modality_input = torch.zeros_like(images)

            single_modality_input[
                :, modality_index:modality_index + 1
            ] = images[
                :, modality_index:modality_index + 1
            ]

            features = backbone.forward_features(
                single_modality_input
            )

            modality_features[modality_name] = {
                key: value.detach()
                for key, value in features.items()
            }

    return modality_features


# ============================================================
# FEATURE MATCHING LOSS
# ============================================================

def calculate_feature_loss(predicted_features, target_features):
    """
    Calculate mean MSE across all five feature levels.
    """

    losses = []

    for feature_name in FEATURE_CHANNELS:

        predicted = predicted_features[feature_name].float()
        target = target_features[feature_name].float()

        level_loss = F.mse_loss(predicted, target)

        losses.append(level_loss)

    return torch.stack(losses).mean()


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(epoch):

    prompt_bank.train()
    backbone.eval()

    mapping_loss_totals = {
        mapping: 0.0 for mapping in MAPPINGS
    }

    mapping_counts = {
        mapping: 0 for mapping in MAPPINGS
    }

    total_batches = 0

    for batch_index, batch in enumerate(train_loader):

        if (
            MAX_TRAIN_BATCHES is not None
            and batch_index >= MAX_TRAIN_BATCHES
        ):
            break

        images = batch["image"].to(
            DEVICE,
            non_blocking=True,
        )

        # Extract four sets of frozen features once per batch.
        modality_features = extract_single_modality_features(
            images
        )

        # Clear gradients once.
        optimizer.zero_grad(set_to_none=True)

        # Train all 12 mappings for this batch.
        for source_modality, target_modality in MAPPINGS:

            source_features = modality_features[source_modality]
            target_features = modality_features[target_modality]

            translated_features = prompt_bank(
                source_modality,
                target_modality,
                source_features,
            )

            loss = calculate_feature_loss(
                translated_features,
                target_features,
            )

            # Each mapping has its own prompt parameters.
            # Backward separately to release its computation graph.
            loss.backward()

            mapping_loss_totals[
                (source_modality, target_modality)
            ] += loss.item()

            mapping_counts[
                (source_modality, target_modality)
            ] += 1

            del translated_features
            del loss

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            GRAD_CLIP,
        )

        optimizer.step()

        total_batches += 1

        if (batch_index + 1) % 10 == 0:
            print(
                f"Epoch {epoch} | "
                f"Batch {batch_index + 1}/{len(train_loader)}"
            )

        del modality_features
        del images

    average_mapping_losses = {}

    for mapping in MAPPINGS:

        count = mapping_counts[mapping]

        average_mapping_losses[mapping] = (
            mapping_loss_totals[mapping] / max(count, 1)
        )

    epoch_loss = float(
        np.mean(list(average_mapping_losses.values()))
    )

    return epoch_loss, average_mapping_losses, total_batches


# ============================================================
# VALIDATE ALL 12 MAPPINGS
# ============================================================

@torch.no_grad()
def validate_all_mappings():

    prompt_bank.eval()
    backbone.eval()

    mapping_loss_totals = {
        mapping: 0.0 for mapping in MAPPINGS
    }

    mapping_counts = {
        mapping: 0 for mapping in MAPPINGS
    }

    for batch_index, batch in enumerate(val_loader):

        if (
            MAX_VAL_BATCHES is not None
            and batch_index >= MAX_VAL_BATCHES
        ):
            break

        images = batch["image"].to(
            DEVICE,
            non_blocking=True,
        )

        modality_features = extract_single_modality_features(
            images
        )

        for source_modality, target_modality in MAPPINGS:

            source_features = modality_features[source_modality]
            target_features = modality_features[target_modality]

            translated_features = prompt_bank(
                source_modality,
                target_modality,
                source_features,
            )

            loss = calculate_feature_loss(
                translated_features,
                target_features,
            )

            mapping = (source_modality, target_modality)

            mapping_loss_totals[mapping] += loss.item()
            mapping_counts[mapping] += 1

            del translated_features
            del loss

        del modality_features
        del images

    average_mapping_losses = {}

    for mapping in MAPPINGS:

        count = mapping_counts[mapping]

        average_mapping_losses[mapping] = (
            mapping_loss_totals[mapping] / max(count, 1)
        )

    validation_loss = float(
        np.mean(list(average_mapping_losses.values()))
    )

    return validation_loss, average_mapping_losses


# ============================================================
# SAVE CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    epoch,
    best_validation_loss,
):

    torch.save(
        {
            "epoch": epoch,
            "prompt_state_dict": prompt_bank.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_validation_loss": best_validation_loss,
            "modality_names": MODALITIES,
            "feature_channels": FEATURE_CHANNELS,
            "mappings": MAPPINGS,
        },
        path,
    )


# ============================================================
# CSV HISTORY
# ============================================================

def write_history(epoch, split, mapping_losses):

    file_exists = HISTORY_FILE.exists()

    with open(
        HISTORY_FILE,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(
                ["epoch", "split", "source", "target", "feature_loss"]
            )

        for (source, target), loss in mapping_losses.items():

            writer.writerow(
                [epoch, split, source, target, loss]
            )


# ============================================================
# RESUME TRAINING
# ============================================================

start_epoch = 1
best_validation_loss = float("inf")

if not args.smoke_test and LATEST_CHECKPOINT.exists():

    print("Existing Stage 2 checkpoint found.")
    print("Resuming training...")

    resume_checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    prompt_bank.load_state_dict(
        resume_checkpoint["prompt_state_dict"],
        strict=True,
    )

    optimizer.load_state_dict(
        resume_checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        resume_checkpoint["scheduler_state_dict"]
    )

    start_epoch = resume_checkpoint["epoch"] + 1

    best_validation_loss = resume_checkpoint[
        "best_validation_loss"
    ]

    print("Resuming from epoch:", start_epoch)


# ============================================================
# MAIN TRAINING LOOP
# ============================================================

for epoch in range(start_epoch, EPOCHS + 1):

    print("\n" + "=" * 65)
    print(f"STAGE 2 EPOCH {epoch}/{EPOCHS}")
    print("=" * 65)

    train_loss, train_mapping_losses, batches = train_one_epoch(
        epoch
    )

    print("\nTraining summary")
    print("Training batches:", batches)
    print("Average training feature loss:", train_loss)

    write_history(
        epoch,
        "train",
        train_mapping_losses,
    )

    should_validate = (
        epoch == 1
        or epoch % VALIDATE_EVERY == 0
        or epoch == EPOCHS
    )

    if should_validate:

        validation_loss, validation_mapping_losses = (
            validate_all_mappings()
        )

        print("\nValidation summary")
        print("Average validation feature loss:", validation_loss)

        for (source, target), loss in validation_mapping_losses.items():
            print(
                f"{source} -> {target}: {loss:.6f}"
            )

        write_history(
            epoch,
            "validation",
            validation_mapping_losses,
        )

        scheduler.step(validation_loss)

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            save_checkpoint(
                BEST_CHECKPOINT,
                epoch,
                best_validation_loss,
            )

            print("New best Stage 2 checkpoint saved.")

    save_checkpoint(
        LATEST_CHECKPOINT,
        epoch,
        best_validation_loss,
    )

    print(
        "Current learning rate:",
        optimizer.param_groups[0]["lr"],
    )

    print("Latest checkpoint saved.")

print("\n" + "=" * 65)
print("STAGE 2 TRAINING FINISHED")
print("=" * 65)

print("Best validation feature loss:", best_validation_loss)
print("Best checkpoint:", BEST_CHECKPOINT)
print("Latest checkpoint:", LATEST_CHECKPOINT)
print("History:", HISTORY_FILE)

