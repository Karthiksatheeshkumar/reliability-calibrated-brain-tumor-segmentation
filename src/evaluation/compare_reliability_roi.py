
from pathlib import Path
import sys
import argparse
import itertools
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import roc_auc_score, average_precision_score


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.unet3d import UNet3D
from src.models.modality_prompt import (
    CrossModalityPromptBank,
    MODALITIES
)
from src.models.reliability_fusion import (
    ReliabilityAwareSegmenter
)


# ============================================================
# 2. ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Compare two reliability ROI definitions."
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
    "--threshold",
    type=float,
    default=0.5
)

parser.add_argument(
    "--failure-dice",
    type=float,
    default=0.70
)

args = parser.parse_args()

if args.patch_size <= 0:
    raise ValueError("Patch size must be positive.")

if not 0 <= args.overlap < 1:
    raise ValueError("Overlap must be in [0, 1).")

if not 0 < args.threshold < 1:
    raise ValueError("Threshold must be between 0 and 1.")

if not 0 <= args.failure_dice <= 1:
    raise ValueError("Failure Dice must be between 0 and 1.")


# ============================================================
# 3. DEVICE, CHECKPOINTS AND OUTPUT
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BACKBONE_CHECKPOINT = (
    ROOT / "checkpoints/mc_prompt/backbone/best.pth"
)

PROMPT_CHECKPOINT = (
    ROOT / "checkpoints/mc_prompt/stage2/best.pth"
)

STAGE3_CHECKPOINT = (
    ROOT / "checkpoints/mc_prompt/final/best.pth"
)

DATA_DIR = ROOT / "data/processed/val"

OUT_DIR = (
    ROOT
    / "results/evaluation/val_three_models"
    / "reliability_roi_comparison"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("RELIABILITY ROI COMPARISON")
print("=" * 75)

print("Dataset: BraTS 2018 validation")
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Patch size:", args.patch_size)
print("Overlap:", args.overlap)
print("Segmentation threshold:", args.threshold)
print("Failure Dice threshold:", args.failure_dice)
print("Output:", OUT_DIR)


# ============================================================
# 4. CHECKPOINT UTILITIES
# ============================================================

def load_checkpoint(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    return torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )


def get_model_state(checkpoint, path):

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict missing in {path}"
        )

    return checkpoint["model_state_dict"]


# ============================================================
# 5. LOAD PROPOSED MODEL
# ============================================================

def load_proposed_model():

    print("\nLoading Stage 1 backbone...")

    backbone = UNet3D(
        in_channels=4,
        out_channels=3
    )

    backbone_checkpoint = load_checkpoint(
        BACKBONE_CHECKPOINT
    )

    backbone.load_state_dict(
        get_model_state(
            backbone_checkpoint,
            BACKBONE_CHECKPOINT
        ),
        strict=True
    )

    print("Backbone loaded.")

    print("\nLoading Stage 2 prompt bank...")

    prompts = CrossModalityPromptBank()

    prompt_checkpoint = load_checkpoint(
        PROMPT_CHECKPOINT
    )

    if "prompt_state_dict" not in prompt_checkpoint:
        raise KeyError(
            "prompt_state_dict missing in Stage 2 checkpoint."
        )

    prompts.load_state_dict(
        prompt_checkpoint["prompt_state_dict"],
        strict=True
    )

    print("Prompt bank loaded.")

    print("\nLoading Stage 3 proposed model...")

    model = ReliabilityAwareSegmenter(
        backbone,
        prompts
    )

    stage3_checkpoint = load_checkpoint(
        STAGE3_CHECKPOINT
    )

    model.load_state_dict(
        get_model_state(
            stage3_checkpoint,
            STAGE3_CHECKPOINT
        ),
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("Proposed model loaded successfully.")

    print(
        "Checkpoint epoch:",
        stage3_checkpoint.get("epoch")
    )

    print(
        "Checkpoint validation Dice:",
        stage3_checkpoint.get("best_val_dice")
    )

    return model


# ============================================================
# 6. MODALITY COMBINATIONS
# ============================================================

def get_all_combinations():

    return [
        combo
        for n in range(1, 5)
        for combo in itertools.combinations(range(4), n)
    ]


COMBINATIONS = get_all_combinations()


# ============================================================
# 7. PATIENT LOADING
# ============================================================

def load_patient(path):

    with np.load(path) as data:

        image = data["image"].astype(np.float32)
        truth = data["mask"].astype(np.uint8)

    if image.ndim != 4 or image.shape[0] != 4:
        raise ValueError(
            f"Unexpected image shape: {image.shape}"
        )

    if truth.ndim != 4 or truth.shape[0] != 3:
        raise ValueError(
            f"Unexpected mask shape: {truth.shape}"
        )

    if image.shape[1:] != truth.shape[1:]:
        raise ValueError(
            "Image and mask spatial dimensions differ."
        )

    return image, truth


# ============================================================
# 8. SLIDING-WINDOW UTILITIES
# ============================================================

def get_starts(length, patch, stride):

    if length <= patch:
        return [0]

    positions = list(
        range(0, length - patch + 1, stride)
    )

    final_position = length - patch

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def prepare_input(image_np, modality_indices):

    patch = args.patch_size

    x = torch.from_numpy(
        image_np.astype(np.float32, copy=False)
    ).unsqueeze(0)

    modality_mask = torch.zeros(
        1,
        4,
        dtype=torch.float32,
        device=DEVICE
    )

    modality_mask[:, list(modality_indices)] = 1.0

    x = (
        x
        * modality_mask.cpu()[
            :, :, None, None, None
        ]
    )

    original_shape = tuple(x.shape[2:])

    pad_d = max(0, patch - original_shape[0])
    pad_h = max(0, patch - original_shape[1])
    pad_w = max(0, patch - original_shape[2])

    x = F.pad(
        x,
        (0, pad_w, 0, pad_h, 0, pad_d)
    )

    return x, modality_mask, original_shape


# ============================================================
# 9. PROPOSED MODEL SLIDING-WINDOW INFERENCE
# ============================================================

def sliding_window_inference(
    model,
    image_np,
    modality_indices
):

    patch = args.patch_size

    x, modality_mask, original_shape = prepare_input(
        image_np,
        modality_indices
    )

    _, _, depth, height, width = x.shape

    stride = max(
        1,
        int(patch * (1.0 - args.overlap))
    )

    d_starts = get_starts(depth, patch, stride)
    h_starts = get_starts(height, patch, stride)
    w_starts = get_starts(width, patch, stride)

    prediction_sum = torch.zeros(
        1, 3, depth, height, width,
        dtype=torch.float32
    )

    reliability_sum = torch.zeros(
        1, 1, depth, height, width,
        dtype=torch.float32
    )

    count = torch.zeros(
        1, 1, depth, height, width,
        dtype=torch.float32
    )

    with torch.inference_mode():

        for d in d_starts:

            for h in h_starts:

                for w in w_starts:

                    crop = x[
                        :,
                        :,
                        d:d + patch,
                        h:h + patch,
                        w:w + patch
                    ].to(DEVICE)

                    output = model(
                        crop,
                        modality_mask
                    )

                    logits = output[
                        "segmentation_logits"
                    ]

                    reliability_logits = output[
                        "reliability_logits"
                    ]

                    probabilities = torch.sigmoid(
                        logits
                    ).cpu()

                    reliability = torch.sigmoid(
                        reliability_logits
                    ).cpu()

                    prediction_sum[
                        :,
                        :,
                        d:d + patch,
                        h:h + patch,
                        w:w + patch
                    ] += probabilities

                    reliability_sum[
                        :,
                        :,
                        d:d + patch,
                        h:h + patch,
                        w:w + patch
                    ] += reliability

                    count[
                        :,
                        :,
                        d:d + patch,
                        h:h + patch,
                        w:w + patch
                    ] += 1.0

    prediction = (
        prediction_sum / count.clamp_min(1.0)
    )

    reliability_map = (
        reliability_sum / count.clamp_min(1.0)
    )

    prediction = prediction[
        0,
        :,
        :original_shape[0],
        :original_shape[1],
        :original_shape[2]
    ].numpy()

    reliability_map = reliability_map[
        0,
        0,
        :original_shape[0],
        :original_shape[1],
        :original_shape[2]
    ].numpy()

    return prediction, reliability_map


# ============================================================
# 10. DICE METRICS
# ============================================================

def dice_score(prediction, truth):

    prediction = prediction.astype(bool)
    truth = truth.astype(bool)

    pred_sum = int(prediction.sum())
    truth_sum = int(truth.sum())

    if pred_sum == 0 and truth_sum == 0:
        return 1.0

    return float(
        2.0 * np.logical_and(
            prediction,
            truth
        ).sum()
        / (pred_sum + truth_sum)
    )


def calculate_segmentation_metrics(
    probabilities,
    truth
):

    prediction = probabilities >= args.threshold
    truth_bool = truth > 0

    dice_values = []

    for index in range(3):

        dice_values.append(
            dice_score(
                prediction[index],
                truth_bool[index]
            )
        )

    return (
        prediction,
        float(np.mean(dice_values))
    )


# ============================================================
# 11. ECE
# ============================================================

def ece_score(confidence, correctness, bins=15):

    confidence = np.asarray(
        confidence,
        dtype=np.float64
    ).ravel()

    correctness = np.asarray(
        correctness,
        dtype=np.float64
    ).ravel()

    if confidence.size == 0:
        return float("nan")

    edges = np.linspace(
        0.0,
        1.0,
        bins + 1
    )

    ece = 0.0

    for index in range(bins):

        if index == bins - 1:

            selected = (
                (confidence >= edges[index])
                & (confidence <= edges[index + 1])
            )

        else:

            selected = (
                (confidence >= edges[index])
                & (confidence < edges[index + 1])
            )

        if selected.any():

            average_confidence = (
                confidence[selected].mean()
            )

            average_correctness = (
                correctness[selected].mean()
            )

            ece += (
                selected.mean()
                * abs(
                    average_confidence
                    - average_correctness
                )
            )

    return float(ece)


# ============================================================
# 12. CALCULATE METRICS FOR ONE ROI
# ============================================================

def calculate_roi_metrics(
    reliability_map,
    voxel_correctness,
    roi,
    fallback_to_full_volume=False
):

    roi = roi.astype(bool)

    empty_roi = not roi.any()

    used_fallback = False

    if empty_roi and fallback_to_full_volume:

        roi = np.ones_like(
            reliability_map,
            dtype=bool
        )

        used_fallback = True

    if not roi.any():

        return {
            "Brier": float("nan"),
            "ECE": float("nan"),
            "mean_reliability": float("nan"),
            "roi_voxels": 0,
            "empty_roi": True,
            "used_full_volume_fallback": False
        }

    confidence = reliability_map[roi]
    correctness = voxel_correctness[roi]

    brier = float(
        np.mean(
            (confidence - correctness) ** 2
        )
    )

    ece = ece_score(
        confidence,
        correctness
    )

    mean_reliability = float(
        confidence.mean()
    )

    return {
        "Brier": brier,
        "ECE": ece,
        "mean_reliability": mean_reliability,
        "roi_voxels": int(roi.sum()),
        "empty_roi": empty_roi,
        "used_full_volume_fallback": used_fallback
    }


# ============================================================
# 13. FAILURE DETECTION METRICS
# ============================================================

def calculate_failure_metrics(
    labels,
    scores
):

    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)

    valid = np.isfinite(scores)

    valid_labels = labels[valid]
    valid_scores = scores[valid]

    result = {
        "total_scenarios": int(len(labels)),
        "scenarios_with_valid_scores": int(valid.sum()),
        "scenarios_excluded": int((~valid).sum()),
        "failures_in_valid_scenarios": int(
            valid_labels.sum()
        ),
        "failure_prevalence_valid": (
            float(valid_labels.mean())
            if valid_labels.size
            else float("nan")
        ),
        "AUROC": float("nan"),
        "AUPRC": float("nan")
    }

    if valid_labels.size and np.unique(valid_labels).size == 2:

        result["AUROC"] = float(
            roc_auc_score(
                valid_labels,
                valid_scores
            )
        )

        result["AUPRC"] = float(
            average_precision_score(
                valid_labels,
                valid_scores
            )
        )

    return result


# ============================================================
# 14. CSV UTILITIES
# ============================================================

def write_csv(path, rows):

    if not rows:
        raise RuntimeError(
            f"No rows to save: {path}"
        )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


# ============================================================
# 15. SUMMARY
# ============================================================

def summarize_roi(rows, roi_prefix):

    metric_names = [
        "Brier",
        "ECE",
        "mean_reliability"
    ]

    result = {
        "ROI_method": roi_prefix,
        "total_scenarios": len(rows)
    }

    for metric in metric_names:

        key = f"{roi_prefix}_{metric}"

        values = np.asarray(
            [
                row[key]
                for row in rows
                if np.isfinite(row[key])
            ],
            dtype=np.float64
        )

        result[metric + "_mean"] = (
            float(values.mean())
            if values.size
            else float("nan")
        )

        result[metric + "_std"] = (
            float(values.std(ddof=1))
            if values.size > 1
            else 0.0 if values.size == 1
            else float("nan")
        )

        result[metric + "_valid_scenarios"] = int(
            values.size
        )

    empty_key = f"{roi_prefix}_empty_roi"

    result["empty_roi_scenarios"] = int(
        sum(bool(row[empty_key]) for row in rows)
    )

    fallback_key = (
        f"{roi_prefix}_used_full_volume_fallback"
    )

    result["full_volume_fallback_scenarios"] = int(
        sum(bool(row[fallback_key]) for row in rows)
    )

    return result


# ============================================================
# 16. MAIN
# ============================================================

def main():

    model = load_proposed_model()

    patient_files = sorted(
        DATA_DIR.glob("*.npz")
    )

    if not patient_files:
        raise FileNotFoundError(
            f"No validation patients found: {DATA_DIR}"
        )

    if len(patient_files) != 43:
        raise RuntimeError(
            f"Expected 43 validation patients, "
            f"found {len(patient_files)}. "
            "Check the validation split before proceeding."
        )

    print("\nValidation patients:", len(patient_files))
    print("Modality combinations:", len(COMBINATIONS))
    print(
        "Expected scenarios:",
        len(patient_files) * len(COMBINATIONS)
    )

    rows = []

    failure_labels = []

    failure_scores_gt_or_pred = []
    failure_scores_pred_only = []

    total_scenarios = (
        len(patient_files) * len(COMBINATIONS)
    )

    completed = 0

    for patient_index, patient_path in enumerate(
        patient_files,
        1
    ):

        patient_id = patient_path.stem

        print(
            f"\nPatient [{patient_index}/"
            f"{len(patient_files)}]: {patient_id}"
        )

        image, truth = load_patient(
            patient_path
        )

        truth_bool = truth > 0

        for combo in COMBINATIONS:

            completed += 1

            modality_label = "+".join(
                MODALITIES[index]
                for index in combo
            )

            print(
                f"  Scenario [{completed}/{total_scenarios}]: "
                f"{modality_label}"
            )

            probabilities, reliability_map = (
                sliding_window_inference(
                    model,
                    image,
                    combo
                )
            )

            prediction, mean_dice = (
                calculate_segmentation_metrics(
                    probabilities,
                    truth
                )
            )

            # Fractional correctness across WT, TC and ET.
            voxel_correctness = (
                prediction == truth_bool
            ).mean(axis=0).astype(np.float32)

            # Existing ROI:
            # Ground-truth WT OR predicted WT.
            gt_or_pred_roi = (
                truth_bool[0] | prediction[0]
            )

            # Deployment-compatible ROI:
            # Predicted WT only.
            pred_only_roi = prediction[0]

            metrics_gt_or_pred = calculate_roi_metrics(
                reliability_map,
                voxel_correctness,
                gt_or_pred_roi,
                fallback_to_full_volume=True
            )

            metrics_pred_only = calculate_roi_metrics(
                reliability_map,
                voxel_correctness,
                pred_only_roi,
                fallback_to_full_volume=False
            )

            row = {
                "patient_id": patient_id,
                "modalities": modality_label,
                "num_modalities": len(combo),
                "mean_Dice": mean_dice,
                "failure": int(
                    mean_dice < args.failure_dice
                )
            }

            # Existing ROI metrics.
            for key, value in metrics_gt_or_pred.items():

                row[
                    "GT_OR_PRED_" + key
                ] = value

            # Predicted-only ROI metrics.
            for key, value in metrics_pred_only.items():

                row[
                    "PRED_ONLY_" + key
                ] = value

            rows.append(row)

            # Failure label based on actual validation Dice.
            failure_labels.append(
                int(mean_dice < args.failure_dice)
            )

            # High score means higher predicted failure risk.
            failure_scores_gt_or_pred.append(
                1.0 - metrics_gt_or_pred["mean_reliability"]
            )

            failure_scores_pred_only.append(
                1.0 - metrics_pred_only["mean_reliability"]
            )

        # Save progress after each patient.
        write_csv(
            OUT_DIR / "roi_comparison_progress.csv",
            rows
        )

    # ========================================================
    # 17. SAVE SCENARIO RESULTS
    # ========================================================

    scenario_path = (
        OUT_DIR / "roi_comparison_scenarios.csv"
    )

    write_csv(
        scenario_path,
        rows
    )

    # ========================================================
    # 18. ROI SUMMARY
    # ========================================================

    summary_rows = [
        summarize_roi(rows, "GT_OR_PRED"),
        summarize_roi(rows, "PRED_ONLY")
    ]

    write_csv(
        OUT_DIR / "roi_metric_summary.csv",
        summary_rows
    )

    # ========================================================
    # 19. FAILURE DETECTION COMPARISON
    # ========================================================

    failure_gt_or_pred = calculate_failure_metrics(
        failure_labels,
        failure_scores_gt_or_pred
    )

    failure_pred_only = calculate_failure_metrics(
        failure_labels,
        failure_scores_pred_only
    )

    failure_result = {
        "dataset": "BraTS2018 validation",
        "patients": len(patient_files),
        "modality_combinations": len(COMBINATIONS),
        "total_scenarios": len(rows),
        "segmentation_threshold": args.threshold,
        "failure_dice_threshold": args.failure_dice,
        "failure_definition": (
            "Proposed model mean Dice < "
            f"{args.failure_dice}"
        ),
        "failure_count": int(sum(failure_labels)),
        "failure_prevalence": float(
            np.mean(failure_labels)
        ),
        "score_definition": (
            "Failure score = 1 - mean reliability in ROI"
        ),
        "existing_GT_OR_PRED_ROI": failure_gt_or_pred,
        "deployment_PRED_ONLY_ROI": failure_pred_only
    }

    json_path = (
        OUT_DIR / "failure_detection_roi_comparison.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            failure_result,
            file,
            indent=4,
            allow_nan=True
        )

    print("\nSaved:", json_path)

    # ========================================================
    # 20. FINAL REPORT
    # ========================================================

    print("\n" + "=" * 75)
    print("ROI COMPARISON COMPLETED")
    print("=" * 75)

    print("Total scenarios:", len(rows))
    print("Failure cases:", sum(failure_labels))

    print("\nExisting GT OR PRED ROI:")
    print(
        "AUROC:",
        failure_gt_or_pred["AUROC"]
    )
    print(
        "AUPRC:",
        failure_gt_or_pred["AUPRC"]
    )

    print("\nDeployment PREDICTED-ONLY ROI:")
    print(
        "AUROC:",
        failure_pred_only["AUROC"]
    )
    print(
        "AUPRC:",
        failure_pred_only["AUPRC"]
    )

    print(
        "Empty predicted-only ROIs:",
        failure_pred_only["scenarios_excluded"]
    )

    print("\nOutput directory:")
    print(OUT_DIR)

    print("\nNo model training was performed.")
    print("No test data was accessed.")


if __name__ == "__main__":
    main()
