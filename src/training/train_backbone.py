
import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Make src available for imports.
SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from data.dataset import BraTSDataset
from data.modality_masks import (
    random_modality_dropout,
    get_all_single_modality_masks,
    MODALITY_NAMES
)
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
# 2. Training loader
# --------------------------------------------------

def create_training_loader(batch_size):

    dataset = BraTSDataset(
        root_dir="data/processed",
        split="train",
        patch_size=128,
        tumor_patch_probability=0.8,
        training=True
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return loader


# --------------------------------------------------
# 3. Training one epoch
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

    modality_counts = torch.zeros(4)

    for batch_index, batch in enumerate(
        loader,
        start=1
    ):

        images = batch["image"].to(
            device,
            non_blocking=True
        )

        masks = batch["mask"].to(
            device,
            non_blocking=True
        )

        # Randomly remove 1 to 3 MRI modalities.
        images, keep_mask = random_modality_dropout(
            images,
            min_missing=1,
            max_missing=3
        )

        modality_counts += (
            keep_mask.sum(dim=0).detach().cpu()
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

    print("\nModality availability counts:")

    for index, name in enumerate(MODALITY_NAMES):

        print(
            f"    {name}: "
            f"{int(modality_counts[index].item())}"
        )

    return {
        "loss": total_loss / count,
        "dice_loss": total_dice_loss / count,
        "bce_loss": total_bce_loss / count
    }


# --------------------------------------------------
# 4. Calculate full-volume Dice
# --------------------------------------------------

def calculate_volume_dice(
    probabilities,
    target,
    threshold=0.5
):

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
            dice = (
                2.0 * intersection
            ) / denominator

        scores.append(dice)

    return scores


# --------------------------------------------------
# 5. Full-volume single-modality validation
# --------------------------------------------------

@torch.inference_mode()
def validate_backbone(
    model,
    split_dir,
    device,
    patch_size,
    overlap,
    use_amp,
    limit_patients=None
):

    model.eval()

    patient_files = sorted(
        Path(split_dir).glob("*.npz")
    )

    if limit_patients is not None:

        patient_files = patient_files[
            :limit_patients
        ]

    if not patient_files:
        raise RuntimeError(
            f"No patients found in {split_dir}"
        )

    single_masks = get_all_single_modality_masks()

    # Results are stored separately for each available modality.
    scenario_scores = {
        name: []
        for name in MODALITY_NAMES
    }

    print(
        f"\nFull-volume validation patients: "
        f"{len(patient_files)}"
    )

    for patient_index, patient_file in enumerate(
        patient_files,
        start=1
    ):

        with np.load(patient_file) as data:

            image_array = data["image"].astype(
                np.float32
            )

            mask_array = data["mask"].astype(
                np.float32
            )

        image = torch.from_numpy(
            image_array
        ).unsqueeze(0)

        target = torch.from_numpy(mask_array)

        # Evaluate FLAIR-only, T1-only,
        # T1ce-only and T2-only separately.
        for modality_index, modality_mask in enumerate(
            single_masks
        ):

            modality_mask = modality_mask.view(
                1, 4, 1, 1, 1
            )

            masked_image = image * modality_mask

            probabilities = sliding_window_predict(
                model=model,
                image=masked_image,
                device=device,
                patch_size=patch_size,
                overlap=overlap,
                use_amp=use_amp
            )

            scores = calculate_volume_dice(
                probabilities,
                target
            )

            scenario_scores[
                MODALITY_NAMES[modality_index]
            ].append(scores)

            del masked_image, probabilities

        print(
            f"    Patient {patient_index}/"
            f"{len(patient_files)} completed"
        )

        del image, target

    # Average patient scores for each modality.
    results = {}

    for modality_name, scores in scenario_scores.items():

        mean_scores = np.mean(
            np.asarray(scores),
            axis=0
        )

        results[modality_name] = {
            "wt": float(mean_scores[0]),
            "tc": float(mean_scores[1]),
            "et": float(mean_scores[2]),
            "mean": float(mean_scores.mean())
        }

    # Overall mean across four single-modality scenarios.
    overall_mean = np.mean([
        results[name]["mean"]
        for name in MODALITY_NAMES
    ])

    results["overall"] = {
        "mean": float(overall_mean)
    }

    print("\nSINGLE-MODALITY VALIDATION RESULTS")
    print("-" * 60)

    for modality_name in MODALITY_NAMES:

        result = results[modality_name]

        print(
            f"{modality_name:6s} | "
            f"WT: {result['wt']:.4f} | "
            f"TC: {result['tc']:.4f} | "
            f"ET: {result['et']:.4f} | "
            f"Mean: {result['mean']:.4f}"
        )

    print("-" * 60)

    print(
        f"Overall single-modality mean Dice: "
        f"{overall_mean:.4f}"
    )

    return results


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
        "validation_type": "single_modality_full_volume",
        "modality_names": MODALITY_NAMES
    }

    torch.save(checkpoint, path)


# --------------------------------------------------
# 7. Resume checkpoint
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

    if checkpoint.get("validation_type") != (
        "single_modality_full_volume"
    ):
        raise ValueError(
            "Checkpoint validation protocol does not match "
            "the current backbone training protocol."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_dice = checkpoint.get(
        "best_validation_dice",
        -1.0
    )

    print("\nBackbone checkpoint loaded.")
    print(f"Resuming from epoch: {start_epoch}")
    print(f"Previous best Dice: {best_dice:.4f}")

    return start_epoch, best_dice


# --------------------------------------------------
# 8. CSV logging
# --------------------------------------------------

def save_history(path, record):

    fields = [
        "epoch",
        "train_loss",
        "train_dice_loss",
        "train_bce_loss",
        "flair_mean_dice",
        "t1_mean_dice",
        "t1ce_mean_dice",
        "t2_mean_dice",
        "overall_mean_dice",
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
# 9. Main function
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
        "--val-every",
        type=int,
        default=10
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
        "--limit-val-patients",
        type=int,
        default=None
    )

    parser.add_argument(
        "--no-amp",
        action="store_true"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.epochs < 1:
        raise ValueError("epochs must be positive.")

    if args.val_every < 1:
        raise ValueError("val-every must be positive.")

    if args.batch_size < 1:
        raise ValueError("batch-size must be positive.")

    if args.patch_size < 16 or args.patch_size % 16 != 0:
        raise ValueError(
            "patch-size must be a multiple of 16."
        )

    if not 0 <= args.overlap < 1:
        raise ValueError("overlap must be between 0 and 1.")

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    use_amp = (
        device.type == "cuda"
        and not args.no_amp
    )

    print("\n" + "=" * 60)
    print("MC-PROMPT STAGE 1: BACKBONE WARM-UP")
    print("=" * 60)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Mixed precision: {use_amp}")
    print("Random missing modalities: 1 to 3")
    print("Validation: Four single-modality scenarios")

    # Create folders automatically.
    checkpoint_dir = Path(
        "checkpoints/mc_prompt/backbone"
    )

    result_dir = Path(
        "results/mc_prompt/backbone"
    )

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
        result_dir / "backbone_history.csv"
    )

    # Load training dataset.
    train_loader = create_training_loader(
        args.batch_size
    )

    print(
        f"\nTraining patients: "
        f"{len(train_loader.dataset)}"
    )

    # Start a NEW backbone, not the baseline checkpoint.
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

    # Optional checkpoint resume.
    if args.resume:

        resume_path = Path(args.resume)

        if not resume_path.exists():
            raise FileNotFoundError(resume_path)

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
            "Checkpoint already reached requested epochs."
        )
        return

    # Training loop.
    for epoch in range(start_epoch, args.epochs + 1):

        print("\n" + "=" * 60)
        print(f"BACKBONE EPOCH {epoch}/{args.epochs}")
        print("=" * 60)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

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
        print(
            f"Training loss: "
            f"{train_metrics['loss']:.4f}"
        )
        print(
            f"Dice loss: "
            f"{train_metrics['dice_loss']:.4f}"
        )
        print(
            f"BCE loss: "
            f"{train_metrics['bce_loss']:.4f}"
        )

        # Validate at the first epoch and configured intervals.
        should_validate = (
            epoch == start_epoch
            or epoch % args.val_every == 0
        )

        validation_results = None

        if should_validate:

            validation_results = validate_backbone(
                model=model,
                split_dir="data/processed/val",
                device=device,
                patch_size=args.patch_size,
                overlap=args.overlap,
                use_amp=use_amp,
                limit_patients=args.limit_val_patients
            )

            current_dice = (
                validation_results["overall"]["mean"]
            )

            scheduler.step(current_dice)

            if current_dice > best_dice:

                best_dice = current_dice

                save_checkpoint(
                    best_path,
                    epoch,
                    model,
                    optimizer,
                    scaler,
                    scheduler,
                    best_dice
                )

                print(
                    "\nNew best backbone checkpoint saved!"
                )

        else:

            print(
                "\nFull-volume validation skipped "
                "for this epoch."
            )

        current_lr = optimizer.param_groups[0]["lr"]

        # Save latest after every epoch.
        save_checkpoint(
            latest_path,
            epoch,
            model,
            optimizer,
            scaler,
            scheduler,
            best_dice
        )

        if validation_results is None:

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_dice_loss": train_metrics["dice_loss"],
                "train_bce_loss": train_metrics["bce_loss"],
                "flair_mean_dice": "",
                "t1_mean_dice": "",
                "t1ce_mean_dice": "",
                "t2_mean_dice": "",
                "overall_mean_dice": "",
                "learning_rate": current_lr
            }

        else:

            record = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_dice_loss": train_metrics["dice_loss"],
                "train_bce_loss": train_metrics["bce_loss"],
                "flair_mean_dice": validation_results["FLAIR"]["mean"],
                "t1_mean_dice": validation_results["T1"]["mean"],
                "t1ce_mean_dice": validation_results["T1ce"]["mean"],
                "t2_mean_dice": validation_results["T2"]["mean"],
                "overall_mean_dice": validation_results["overall"]["mean"],
                "learning_rate": current_lr
            }

        save_history(
            history_path,
            record
        )

        if device.type == "cuda":

            peak_memory = (
                torch.cuda.max_memory_allocated()
                / (1024 ** 3)
            )

            print(
                f"Peak GPU memory: {peak_memory:.2f} GB"
            )

        print(f"Learning rate: {current_lr:.7f}")
        print(f"Latest checkpoint: {latest_path}")
        print(f"Training history: {history_path}")

    print("\n" + "=" * 60)
    print("MC-PROMPT BACKBONE WARM-UP FINISHED")
    print("=" * 60)

    print(f"Best validation Dice: {best_dice:.4f}")
    print(f"Best checkpoint: {best_path}")
    print(f"Latest checkpoint: {latest_path}")
    print(f"History: {history_path}")


if __name__ == "__main__":
    main()
