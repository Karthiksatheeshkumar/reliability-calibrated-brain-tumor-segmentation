
from pathlib import Path
import sys
import argparse
import itertools
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F

from scipy.ndimage import distance_transform_edt, binary_erosion
from sklearn.metrics import roc_auc_score, average_precision_score

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.unet3d import UNet3D
from src.models.modality_prompt import CrossModalityPromptBank, MODALITIES
from src.models.reliability_fusion import ReliabilityAwareSegmenter


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Full-volume evaluation: baseline vs reliability-aware model"
)

parser.add_argument(
    "--split",
    choices=["val", "test"],
    default="val",
    help="Use val first. Use test only after validating the script."
)

parser.add_argument("--patch-size", type=int, default=128)
parser.add_argument("--overlap", type=float, default=0.5)
parser.add_argument("--threshold", type=float, default=0.5)

parser.add_argument(
    "--failure-dice",
    type=float,
    default=0.70,
    help="Operational failure definition: mean Dice below this value."
)

args = parser.parse_args()

if args.patch_size <= 0:
    raise ValueError("--patch-size must be positive")

if not 0.0 <= args.overlap < 1.0:
    raise ValueError("--overlap must be in [0, 1)")

if not 0.0 < args.threshold < 1.0:
    raise ValueError("--threshold must be between 0 and 1")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASELINE_CHECKPOINT = ROOT / "checkpoints/baseline/best.pth"
BACKBONE_CHECKPOINT = ROOT / "checkpoints/mc_prompt/backbone/best.pth"
PROMPT_CHECKPOINT = ROOT / "checkpoints/mc_prompt/stage2/best.pth"
STAGE3_CHECKPOINT = ROOT / "checkpoints/mc_prompt/final/best.pth"

OUT_DIR = ROOT / "results/evaluation" / args.split
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("BRAIN TUMOR SEGMENTATION FINAL EVALUATION")
print("=" * 70)
print("Split:", args.split)
print("Device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
print("Patch size:", args.patch_size)
print("Overlap:", args.overlap)
print("Segmentation threshold:", args.threshold)
print("Failure Dice threshold:", args.failure_dice)
print("Output directory:", OUT_DIR)


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    return torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )


def get_model_state(checkpoint, checkpoint_path):
    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"'model_state_dict' missing from checkpoint: {checkpoint_path}"
        )
    return checkpoint["model_state_dict"]


def load_baseline_model():
    print("\nLoading baseline 3D U-Net...")

    model = UNet3D(
        in_channels=4,
        out_channels=3
    )

    checkpoint = load_checkpoint(BASELINE_CHECKPOINT)

    model.load_state_dict(
        get_model_state(checkpoint, BASELINE_CHECKPOINT),
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("Baseline model loaded successfully.")

    return model


def load_proposed_model():
    print("\nLoading proposed reliability-aware model...")

    backbone = UNet3D(
        in_channels=4,
        out_channels=3
    )

    backbone_checkpoint = load_checkpoint(BACKBONE_CHECKPOINT)

    backbone.load_state_dict(
        get_model_state(backbone_checkpoint, BACKBONE_CHECKPOINT),
        strict=True
    )

    prompts = CrossModalityPromptBank()

    prompt_checkpoint = load_checkpoint(PROMPT_CHECKPOINT)

    if "prompt_state_dict" not in prompt_checkpoint:
        raise KeyError(
            "'prompt_state_dict' missing from Stage 2 checkpoint."
        )

    prompts.load_state_dict(
        prompt_checkpoint["prompt_state_dict"],
        strict=True
    )

    model = ReliabilityAwareSegmenter(
        backbone,
        prompts
    )

    stage3_checkpoint = load_checkpoint(STAGE3_CHECKPOINT)

    model.load_state_dict(
        get_model_state(stage3_checkpoint, STAGE3_CHECKPOINT),
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("Proposed model loaded successfully.")
    print("Stage 3 checkpoint epoch:", stage3_checkpoint.get("epoch"))
    print(
        "Stage 3 best validation Dice:",
        stage3_checkpoint.get("best_val_dice")
    )

    return model


# ============================================================
# MODALITY COMBINATIONS
# ============================================================

def get_all_combinations():
    return [
        combo
        for n in range(1, 5)
        for combo in itertools.combinations(range(4), n)
    ]


COMBINATIONS = get_all_combinations()

print("\nNumber of modality combinations:", len(COMBINATIONS))


# ============================================================
# SLIDING-WINDOW UTILITIES
# ============================================================

def get_starts(length, patch, stride):
    if length <= patch:
        return [0]

    positions = list(range(0, length - patch + 1, stride))

    final_position = length - patch

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def prepare_input(image_np, modality_indices, patch):
    """
    image_np shape: (4, X, Y, Z)
    """

    x = torch.from_numpy(
        image_np.astype(np.float32, copy=False)
    ).unsqueeze(0)

    modality_mask = torch.zeros(
        1, 4, dtype=torch.float32, device=DEVICE
    )

    modality_mask[:, list(modality_indices)] = 1.0

    # Remove missing modalities.
    x = x * modality_mask.cpu()[:, :, None, None, None]

    original_shape = tuple(x.shape[2:])

    # F.pad order: W, H, D.
    pad_d = max(0, patch - original_shape[0])
    pad_h = max(0, patch - original_shape[1])
    pad_w = max(0, patch - original_shape[2])

    x = F.pad(
        x,
        (0, pad_w, 0, pad_h, 0, pad_d)
    )

    return x, modality_mask, original_shape


def sliding_window_inference(
    model,
    image_np,
    modality_indices,
    proposed=False
):
    """
    Returns:
        segmentation probabilities: (3, X, Y, Z)
        reliability probabilities: (X, Y, Z), or None
    """

    patch = args.patch_size

    x, modality_mask, original_shape = prepare_input(
        image_np,
        modality_indices,
        patch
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

    if proposed:
        reliability_sum = torch.zeros(
            1, 1, depth, height, width,
            dtype=torch.float32
        )
    else:
        reliability_sum = None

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

                    if proposed:
                        output = model(crop, modality_mask)

                        logits = output["segmentation_logits"]

                        reliability_logits = output["reliability_logits"]

                        probabilities = torch.sigmoid(logits).cpu()

                        reliability = torch.sigmoid(
                            reliability_logits
                        ).cpu()

                        reliability_sum[
                            :,
                            :,
                            d:d + patch,
                            h:h + patch,
                            w:w + patch
                        ] += reliability

                    else:
                        logits = model(crop)

                        probabilities = torch.sigmoid(
                            logits
                        ).cpu()

                    prediction_sum[
                        :,
                        :,
                        d:d + patch,
                        h:h + patch,
                        w:w + patch
                    ] += probabilities

                    count[
                        :,
                        :,
                        d:d + patch,
                        h:h + patch,
                        w:w + patch
                    ] += 1.0

    prediction = prediction_sum / count.clamp_min(1.0)

    prediction = prediction[
        0,
        :,
        :original_shape[0],
        :original_shape[1],
        :original_shape[2]
    ].numpy()

    if proposed:
        reliability_map = reliability_sum / count.clamp_min(1.0)

        reliability_map = reliability_map[
            0,
            0,
            :original_shape[0],
            :original_shape[1],
            :original_shape[2]
        ].numpy()
    else:
        reliability_map = None

    return prediction, reliability_map


# ============================================================
# SEGMENTATION METRICS
# ============================================================

def dice_score(prediction, truth):
    prediction = prediction.astype(bool)
    truth = truth.astype(bool)

    pred_sum = int(prediction.sum())
    truth_sum = int(truth.sum())

    if pred_sum == 0 and truth_sum == 0:
        return 1.0

    return float(
        2.0 * np.logical_and(prediction, truth).sum()
        / (pred_sum + truth_sum)
    )


def iou_score(prediction, truth):
    prediction = prediction.astype(bool)
    truth = truth.astype(bool)

    intersection = np.logical_and(
        prediction, truth
    ).sum()

    union = np.logical_or(
        prediction, truth
    ).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


def hd95_score(prediction, truth, spacing):
    """
    Symmetric 95th-percentile Hausdorff distance.
    Returns distance in mm when spacing is in mm.

    If exactly one mask is empty, HD95 is undefined and NaN
    is returned rather than inventing a finite distance.
    """

    prediction = prediction.astype(bool)
    truth = truth.astype(bool)

    if not prediction.any() and not truth.any():
        return 0.0

    if not prediction.any() or not truth.any():
        return float("nan")

    structure = np.ones((3, 3, 3), dtype=bool)

    pred_surface = prediction & ~binary_erosion(
        prediction,
        structure=structure,
        border_value=0
    )

    truth_surface = truth & ~binary_erosion(
        truth,
        structure=structure,
        border_value=0
    )

    distance_to_truth = distance_transform_edt(
        ~truth_surface,
        sampling=spacing
    )

    distance_to_prediction = distance_transform_edt(
        ~pred_surface,
        sampling=spacing
    )

    distances_pred_to_truth = distance_to_truth[pred_surface]
    distances_truth_to_pred = distance_to_prediction[truth_surface]

    distances = np.concatenate(
        [distances_pred_to_truth, distances_truth_to_pred]
    )

    if distances.size == 0:
        return float("nan")

    return float(np.percentile(distances, 95))


def calculate_segmentation_metrics(
    prediction_probabilities,
    truth,
    spacing
):
    prediction = prediction_probabilities >= args.threshold
    truth = truth > 0

    region_names = ["WT", "TC", "ET"]

    results = {}

    dice_values = []
    iou_values = []
    hd95_values = []

    for index, region in enumerate(region_names):

        pred_region = prediction[index]
        true_region = truth[index]

        dice = dice_score(pred_region, true_region)
        iou = iou_score(pred_region, true_region)
        hd95 = hd95_score(
            pred_region,
            true_region,
            spacing
        )

        results[f"{region}_Dice"] = dice
        results[f"{region}_IoU"] = iou
        results[f"{region}_HD95_mm"] = hd95

        dice_values.append(dice)
        iou_values.append(iou)
        hd95_values.append(hd95)

    results["mean_Dice"] = float(np.mean(dice_values))
    results["mean_IoU"] = float(np.mean(iou_values))

    # Mean HD95 ignores undefined cases (one empty mask).
    finite_hd95 = [
        value for value in hd95_values
        if np.isfinite(value)
    ]

    results["mean_HD95_mm"] = (
        float(np.mean(finite_hd95))
        if finite_hd95 else float("nan")
    )

    return results, prediction


# ============================================================
# RELIABILITY METRICS
# ============================================================

def ece_score(confidence, correctness, bins=15):
    confidence = np.asarray(
        confidence, dtype=np.float64
    ).ravel()

    correctness = np.asarray(
        correctness, dtype=np.float64
    ).ravel()

    edges = np.linspace(0.0, 1.0, bins + 1)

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
            average_confidence = confidence[selected].mean()
            average_correctness = correctness[selected].mean()

            ece += (
                selected.mean()
                * abs(average_confidence - average_correctness)
            )

    return float(ece)


def calculate_reliability_metrics(
    reliability_map,
    prediction,
    truth
):
    """
    The reliability target is fractional correctness across WT/TC/ET.

    Metrics are calculated in a tumor-focused ROI:
    ground-truth WT OR predicted WT.

    This avoids allowing the large background volume to dominate
    the reliability summary.
    """

    truth_bool = truth > 0

    # IMPORTANT: preserve fractional values (0, 1/3, 2/3, 1).
    voxel_correctness = (
        prediction == truth_bool
    ).mean(axis=0).astype(np.float32)

    roi = (
        truth_bool[0]
        | prediction[0]
    )

    # Fallback for an empty ROI.
    if not roi.any():
        roi = np.ones_like(reliability_map, dtype=bool)

    confidence = reliability_map[roi]
    correctness = voxel_correctness[roi]

    brier = float(
        np.mean((confidence - correctness) ** 2)
    )

    ece = ece_score(
        confidence,
        correctness
    )

    mean_reliability = float(confidence.mean())

    return {
        "reliability_Brier": brier,
        "reliability_ECE": ece,
        "mean_reliability_ROI": mean_reliability
    }


# ============================================================
# DATASET UTILITIES
# ============================================================

def load_patient(path):
    with np.load(path) as data:
        image = data["image"].astype(np.float32)
        truth = data["mask"].astype(np.uint8)

        if "spacing" in data:
            spacing = np.asarray(
                data["spacing"],
                dtype=np.float64
            ).reshape(-1)
        else:
            spacing = np.ones(3, dtype=np.float64)

    if image.ndim != 4 or image.shape[0] != 4:
        raise ValueError(
            f"Unexpected image shape in {path}: {image.shape}"
        )

    if truth.ndim != 4 or truth.shape[0] != 3:
        raise ValueError(
            f"Unexpected mask shape in {path}: {truth.shape}"
        )

    if image.shape[1:] != truth.shape[1:]:
        raise ValueError(
            f"Image/mask shape mismatch in {path}"
        )

    if spacing.size != 3 or np.any(spacing <= 0):
        raise ValueError(
            f"Invalid spacing in {path}: {spacing}"
        )

    return image, truth, spacing


# ============================================================
# CSV UTILITIES
# ============================================================

def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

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


def aggregate_results(rows):
    summary = []

    models = ["Baseline_3D_UNet", "Proposed_Reliability_Aware"]

    metric_names = [
        "WT_Dice", "TC_Dice", "ET_Dice", "mean_Dice",
        "WT_IoU", "TC_IoU", "ET_IoU", "mean_IoU",
        "WT_HD95_mm", "TC_HD95_mm", "ET_HD95_mm", "mean_HD95_mm",
        "reliability_Brier", "reliability_ECE",
        "mean_reliability_ROI"
    ]

    for model_name in models:
        for combo in COMBINATIONS:

            label = "+".join(
                MODALITIES[index] for index in combo
            )

            selected = [
                row for row in rows
                if row["model"] == model_name
                and row["modalities"] == label
            ]

            item = {
                "model": model_name,
                "modalities": label,
                "num_modalities": len(combo),
                "patients": len(selected)
            }

            for metric in metric_names:

                values = np.asarray(
                    [
                        row[metric]
                        for row in selected
                        if row[metric] is not None
                        and np.isfinite(row[metric])
                    ],
                    dtype=np.float64
                )

                if values.size:
                    item[metric + "_mean"] = float(values.mean())
                    item[metric + "_std"] = (
                        float(values.std(ddof=1))
                        if values.size > 1 else 0.0
                    )
                    item[metric + "_valid_n"] = int(values.size)
                else:
                    item[metric + "_mean"] = float("nan")
                    item[metric + "_std"] = float("nan")
                    item[metric + "_valid_n"] = 0

            summary.append(item)

    return summary


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("\nLoading models...")

    baseline_model = load_baseline_model()
    proposed_model = load_proposed_model()

    data_dir = ROOT / "data/processed" / args.split

    patient_files = sorted(data_dir.glob("*.npz"))

    if not patient_files:
        raise FileNotFoundError(
            f"No patient NPZ files found in {data_dir}"
        )

    print("\nPatients found:", len(patient_files))
    print("Model evaluations per patient:", 2 * len(COMBINATIONS))
    print("Total patient/scenario evaluations:",
          len(patient_files) * 2 * len(COMBINATIONS))

    rows = []

    failure_labels = []
    failure_scores = []

    total_scenarios = len(patient_files) * len(COMBINATIONS)
    completed_scenarios = 0

    for patient_index, patient_path in enumerate(patient_files, 1):

        patient_id = patient_path.stem

        print(
            f"\nPatient [{patient_index}/{len(patient_files)}]: "
            f"{patient_id}"
        )

        image, truth, spacing = load_patient(patient_path)

        for combo in COMBINATIONS:

            modality_label = "+".join(
                MODALITIES[index] for index in combo
            )

            completed_scenarios += 1

            print(
                f"  Scenario [{completed_scenarios}/{total_scenarios}]: "
                f"{modality_label}"
            )

            # ------------------------------------------------
            # BASELINE MODEL
            # ------------------------------------------------

            baseline_probabilities, _ = sliding_window_inference(
                baseline_model,
                image,
                combo,
                proposed=False
            )

            baseline_metrics, _ = calculate_segmentation_metrics(
                baseline_probabilities,
                truth,
                spacing
            )

            baseline_row = {
                "patient_id": patient_id,
                "model": "Baseline_3D_UNet",
                "modalities": modality_label,
                "num_modalities": len(combo)
            }

            baseline_row.update(baseline_metrics)

            baseline_row.update({
                "reliability_Brier": float("nan"),
                "reliability_ECE": float("nan"),
                "mean_reliability_ROI": float("nan")
            })

            rows.append(baseline_row)

            # ------------------------------------------------
            # PROPOSED MODEL
            # ------------------------------------------------

            proposed_probabilities, reliability_map = (
                sliding_window_inference(
                    proposed_model,
                    image,
                    combo,
                    proposed=True
                )
            )

            proposed_metrics, proposed_prediction = (
                calculate_segmentation_metrics(
                    proposed_probabilities,
                    truth,
                    spacing
                )
            )

            reliability_metrics = calculate_reliability_metrics(
                reliability_map,
                proposed_prediction,
                truth
            )

            proposed_row = {
                "patient_id": patient_id,
                "model": "Proposed_Reliability_Aware",
                "modalities": modality_label,
                "num_modalities": len(combo)
            }

            proposed_row.update(proposed_metrics)
            proposed_row.update(reliability_metrics)

            rows.append(proposed_row)

            # ------------------------------------------------
            # FAILURE DETECTION
            # ------------------------------------------------

            is_failure = (
                proposed_metrics["mean_Dice"] < args.failure_dice
            )

            failure_labels.append(int(is_failure))

            failure_scores.append(
                1.0 - reliability_metrics["mean_reliability_ROI"]
            )

        # Save intermediate progress after each patient.
        # This helps preserve completed results if the run stops.
        if rows:
            write_csv(
                OUT_DIR / "patient_scenario_metrics_progress.csv",
                rows
            )

    # ========================================================
    # SAVE FINAL PATIENT-LEVEL RESULTS
    # ========================================================

    patient_csv = OUT_DIR / "patient_scenario_metrics.csv"

    write_csv(patient_csv, rows)

    # ========================================================
    # SAVE SCENARIO SUMMARY
    # ========================================================

    summary = aggregate_results(rows)

    summary_csv = OUT_DIR / "summary_by_model_and_modality.csv"

    write_csv(summary_csv, summary)

    # ========================================================
    # FAILURE DETECTION SUMMARY
    # ========================================================

    failure_result = {
        "failure_dice_threshold": args.failure_dice,
        "failure_definition": (
            f"Proposed model mean Dice < {args.failure_dice}"
        ),
        "number_of_scenarios": len(failure_labels),
        "number_of_failures": int(sum(failure_labels)),
        "failure_AUROC": float("nan"),
        "failure_AUPRC": float("nan")
    }

    labels = np.asarray(failure_labels, dtype=int)
    scores = np.asarray(failure_scores, dtype=float)

    if len(np.unique(labels)) == 2:

        failure_result["failure_AUROC"] = float(
            roc_auc_score(labels, scores)
        )

        failure_result["failure_AUPRC"] = float(
            average_precision_score(labels, scores)
        )

        print("\nFailure detection:")
        print("AUROC:", failure_result["failure_AUROC"])
        print("AUPRC:", failure_result["failure_AUPRC"])

    else:
        print(
            "\nFailure AUROC/AUPRC unavailable: "
            "only one failure class was observed."
        )

    failure_json = OUT_DIR / "failure_detection_summary.json"

    with open(
        failure_json,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            failure_result,
            file,
            indent=4,
            allow_nan=True
        )

    # ========================================================
    # FINISH
    # ========================================================

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print("Split:", args.split)
    print("Patients evaluated:", len(patient_files))
    print("Modality combinations:", len(COMBINATIONS))
    print("Models evaluated: 2")
    print("Patient/scenario rows:", len(rows))

    print("\nOutput files:")
    print(patient_csv)
    print(summary_csv)
    print(failure_json)

    print("\nRemember:")
    print("- Validation results are for model-development checks.")
    print("- Do not tune the model using test-set results.")
    print("- HD95 is reported in mm using the saved voxel spacing.")


if __name__ == "__main__":
    main()

