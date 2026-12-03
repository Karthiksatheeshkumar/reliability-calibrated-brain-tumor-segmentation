
import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Add src to Python's module search path.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from data.dataset import BraTSDataset
from models.unet3d import UNet3D
from training.losses import DiceBCELoss
from evaluation.sliding_window import sliding_window_predict


# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# 2. Training data loader
# --------------------------------------------------

def create_training_loader(batch_size):

    train_dataset = BraTSDataset(
        root_dir="data/processed",
        split="train",
        patch_size=128,
        tumor_patch_probability=0.8,
        training=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader


# --------------------------------------------------
# 3. One training epoch
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp
):

    model.train()

    total_loss = 0.0
    total_dice_loss = 0.0
    total_bce_loss = 0.0

    for batch_index, batch in enumerate(loader, start=1):

        images = batch["image"].to(
            device,
            non_blocking=True
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp
        ):

            logits = model(images)

            loss, dice_loss, bce_loss = criterion(
                logits,
                masks
            )

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_dice_loss += dice_loss.item()
        total_bce_loss += bce_loss.item()

        if batch_index % 10 == 0:
            print(
                f"    Batch {batch_index}/{len(loader)} "
                f"| Loss: {loss.item():.4f}"
            )

    count = len(loader)

    return {
        "loss": total_loss / count,
        "dice_loss": total_dice_loss / count,
        "bce_loss": total_bce_loss / count
    }


# --------------------------------------------------
# 4. Full-volume Dice calculation
# --------------------------------------------------

def calculate_volume_dice(probabilities, target, threshold=0.5):

    prediction = probabilities >= threshold
    target = target >= 0.5

    scores = []

    for region in range(3):

        pred_region = prediction[region]
        target_region = target[region]

        intersection = (
            pred_region & target_region
        ).sum().item()

        denominator = (
            pred_region.sum().item()
            + target_region.sum().item()
        )

        if denominator == 0:
            dice = 1.0
        else:
            dice = (2.0 * intersection) / denominator

        scores.append(dice)

    return scores


# --------------------------------------------------
# 5. Full-volume validation
# --------------------------------------------------

@torch.inference_mode()
def validate_full_volumes(
    model,
    split_dir,
    device,
    patch_size,
    overlap,
    use_amp
):

    model.eval()

    patient_files = sorted(
        Path(split_dir).glob("*.npz")
    )

    if not patient_files:
        raise RuntimeError(
            f"No validation patients found in {split_dir}"
        )

    all_scores = []

    print(
        f"\nFull-volume validation patients: "
        f"{len(patient_files)}"
    )

    for patient_index, patient_file in enumerate(
        patient_files,
        start=1
    ):

        with np.load(patient_file) as data:
            image_array = data["image"].astype(np.float32)
            mask_array = data["mask"].astype(np.float32)

        # Full image: (1, 4, 240, 240, 155)
        image = torch.from_numpy(
            image_array
        ).unsqueeze(0)

        # Full ground truth: (3, 240, 240, 155)
        target = torch.from_numpy(mask_array)

        probabilities = sliding_window_predict(
            model=model,
            image=image,
            device=device,
            patch_size=patch_size,
            overlap=overlap,
            use_amp=use_amp
        )

        patient_scores = calculate_volume_dice(
            probabilities,
            target
        )

        all_scores.append(patient_scores)

        print(
            f"    Patient {patient_index}/{len(patient_files)} "
            f"| WT: {patient_scores[0]:.4f} "
            f"| TC: {patient_scores[1]:.4f} "
            f"| ET: {patient_scores[2]:.4f}"
        )

        del image, target, probabilities

    mean_scores = np.mean(
        np.asarray(all_scores),
        axis=0
    )

    return {
        "wt_dice": float(mean_scores[0]),
        "tc_dice": float(mean_scores[1]),
        "et_dice": float(mean_scores[2]),
        "mean_dice": float(mean_scores.mean())
    }


# --------------------------------------------------
# 6. Checkpoint saving
# --------------------------------------------------

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scaler,
    scheduler,
    best_dice
):

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_validation_dice": best_dice,
        "validation_type": "full_volume"
    }

    torch.save(checkpoint, path)


# --------------------------------------------------
# 7. Resume training
# --------------------------------------------------

def resume_checkpoint(
    path,
    model,
    optimizer,
    scaler,
    scheduler,
    device
):

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    if "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    start_epoch = checkpoint["epoch"] + 1

    # Old checkpoint used patch-level validation.
    # Do not compare its score with full-volume Dice.
    if checkpoint.get("validation_type") == "full_volume":
        best_dice = checkpoint.get(
            "best_validation_dice",
            -1.0
        )
    else:
        best_dice = -1.0

    print("\nCheckpoint loaded successfully.")
    print(f"Resuming from epoch: {start_epoch}")
    print(f"Previous full-volume best Dice: {best_dice:.4f}")

    return start_epoch, best_dice


# --------------------------------------------------
# 8. CSV history
# --------------------------------------------------

def save_history(path, record):

    fields = [
        "epoch",
        "train_loss",
        "train_dice_loss",
        "train_bce_loss",
        "val_wt_dice",
        "val_tc_dice",
        "val_et_dice",
        "val_mean_dice",
        "learning_rate"
    ]

    file_exists = Path(path).exists()

    with open(path, "a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


# --------------------------------------------------
# 9. Main training function
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--val-every",
        type=int,
        default=5
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None
    )

    parser.add_argument(
        "--no-amp",
        action="store_true"
    )

    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1.")

    if args.val_every < 1:
        raise ValueError("--val-every must be at least 1.")

    if args.patch_size < 16 or args.patch_size % 16 != 0:
        raise ValueError(
            "--patch-size must be a multiple of 16."
        )

    if not 0 <= args.overlap < 1:
        raise ValueError("--overlap must be between 0 and 1.")

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_amp = (
        device.type == "cuda"
        and not args.no_amp
    )

    print("\n" + "=" * 60)
    print("FULL-VOLUME BASELINE 3D U-NET TRAINING")
    print("=" * 60)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Total epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Mixed precision: {use_amp}")
    print(f"Validation interval: {args.val_every} epoch(s)")
    print(f"Validation patch: {args.patch_size}³")
    print(f"Patch overlap: {args.overlap}")

    # Directories
    checkpoint_dir = Path("checkpoints/baseline")
    result_dir = Path("results/baseline")

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    latest_path = checkpoint_dir / "latest.pth"
    best_path = checkpoint_dir / "best.pth"

    history_path = (
        result_dir / "training_history_full_volume.csv"
    )

    # Training loader
    train_loader = create_training_loader(
        args.batch_size
    )

    print(f"\nTraining patients: {len(train_loader.dataset)}")

    # Model
    model = UNet3D(
        in_channels=4,
        out_channels=3
    ).to(device)

    criterion = DiceBCELoss(
        dice_weight=0.5,
        bce_weight=0.5
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=10
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    start_epoch = 1
    best_dice = -1.0

    # Resume, if requested.
    if args.resume:

        resume_path = Path(args.resume)

        if not resume_path.exists():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {resume_path}"
            )

        start_epoch, best_dice = resume_checkpoint(
            resume_path,
            model,
            optimizer,
            scaler,
            scheduler,
            device
        )

    if start_epoch > args.epochs:
        print(
            "\nCheckpoint already reached the requested "
            "number of epochs."
        )
        return

    # Main loop
    for epoch in range(start_epoch, args.epochs + 1):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch}/{args.epochs}")
        print("=" * 60)

        train_metrics = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp
        )

        print("\nTraining results:")
        print(f"Training loss: {train_metrics['loss']:.4f}")
        print(
            f"Training Dice loss: "
            f"{train_metrics['dice_loss']:.4f}"
        )
        print(
            f"Training BCE loss: "
            f"{train_metrics['bce_loss']:.4f}"
        )

        # Validate on the first resumed epoch and
        # then at the configured interval.
        should_validate = (
            epoch == start_epoch
            or epoch % args.val_every == 0
        )

        validation_metrics = None

        if should_validate:

            validation_metrics = validate_full_volumes(
                model=model,
                split_dir="data/processed/val",
                device=device,
                patch_size=args.patch_size,
                overlap=args.overlap,
                use_amp=use_amp
            )

            print("\nFULL-VOLUME VALIDATION RESULTS:")
            print(
                f"WT Dice: "
                f"{validation_metrics['wt_dice']:.4f}"
            )
            print(
                f"TC Dice: "
                f"{validation_metrics['tc_dice']:.4f}"
            )
            print(
                f"ET Dice: "
                f"{validation_metrics['et_dice']:.4f}"
            )
            print(
                f"Mean Dice: "
                f"{validation_metrics['mean_dice']:.4f}"
            )

            scheduler.step(
                validation_metrics["mean_dice"]
            )

            if validation_metrics["mean_dice"] > best_dice:

                best_dice = validation_metrics["mean_dice"]

                save_checkpoint(
                    best_path,
                    epoch,
                    model,
                    optimizer,
                    scaler,
                    scheduler,
                    best_dice
                )

                print("\nNew best full-volume checkpoint saved!")

        else:
            print(
                "\nFull-volume validation skipped "
                "for this epoch."
            )

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning rate: {current_lr:.7f}")

        # Save latest checkpoint after every epoch.
        save_checkpoint(
            latest_path,
            epoch,
            model,
            optimizer,
            scaler,
            scheduler,
            best_dice
        )

        # Save CSV record.
        record = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_dice_loss": train_metrics["dice_loss"],
            "train_bce_loss": train_metrics["bce_loss"],
            "val_wt_dice": (
                validation_metrics["wt_dice"]
                if validation_metrics else ""
            ),
            "val_tc_dice": (
                validation_metrics["tc_dice"]
                if validation_metrics else ""
            ),
            "val_et_dice": (
                validation_metrics["et_dice"]
                if validation_metrics else ""
            ),
            "val_mean_dice": (
                validation_metrics["mean_dice"]
                if validation_metrics else ""
            ),
            "learning_rate": current_lr
        }

        save_history(
            history_path,
            record
        )

        if device.type == "cuda":
            peak_memory = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
            )

            print(
                f"Peak allocated GPU memory: "
                f"{peak_memory:.2f} GB"
            )

            torch.cuda.reset_peak_memory_stats()

        print(f"Latest checkpoint: {latest_path}")
        print(f"Training history: {history_path}")

    print("\n" + "=" * 60)
    print("FULL-VOLUME BASELINE TRAINING FINISHED")
    print("=" * 60)

    print(f"Best full-volume validation Dice: {best_dice:.4f}")
    print(f"Best checkpoint: {best_path}")
    print(f"Latest checkpoint: {latest_path}")
    print(f"Training history: {history_path}")


if __name__ == "__main__":
    main()


