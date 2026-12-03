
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

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
)


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.unet3d import UNet3D
from src.models.modality_prompt import CrossModalityPromptBank, MODALITIES
from src.models.reliability_fusion import ReliabilityAwareSegmenter


# ============================================================
# 2. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Full-volume four-model validation evaluation: "
        "Baseline vs Ablation vs Proposed vs ET-weighted"
    )
)

parser.add_argument(
    "--split",
    choices=["val", "test"],
    default="val",
    help="Use validation first. Use test only after freezing decisions."
)

parser.add_argument("--patch-size", type=int, default=128)
parser.add_argument("--overlap", type=float, default=0.5)
parser.add_argument("--threshold", type=float, default=0.5)

parser.add_argument(
    "--failure-dice",
    type=float,
    default=0.70,
    help="Failure is defined as proposed mean Dice below this value."
)

args = parser.parse_args()


    

if args.patch_size <= 0:
    raise ValueError("--patch-size must be positive")

if not 0.0 <= args.overlap < 1.0:
    raise ValueError("--overlap must be in [0, 1)")

if not 0.0 < args.threshold < 1.0:
    raise ValueError("--threshold must be between 0 and 1")

if not 0.0 <= args.failure_dice <= 1.0:
    raise ValueError("--failure-dice must be between 0 and 1")


# ============================================================
# 3. FROZEN VALIDATION-DERIVED FAILURE THRESHOLD
# ============================================================

# This threshold was selected using validation data.
# Do not change it using test-set results.

FAILURE_SCORE_THRESHOLD = 0.16292381286621094


# ============================================================
# 4. DEVICE AND CHECKPOINT PATHS
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASELINE_CHECKPOINT = (
    ROOT / "checkpoints/baseline/best.pth"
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

ET_WEIGHTED_CHECKPOINT = (
    ROOT / "checkpoints/mc_prompt/stage3_etweighted/best.pth"
)

ABLATION_CHECKPOINT = (
    ROOT / "checkpoints/ablation/without_reliability/best.pth"
)


# Separate output folders protect previous evaluation results.
OUT_DIR = (
    ROOT
    / "results/evaluation"
    / f"{args.split}_etweighted_comparison"
)

if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory is not empty: {OUT_DIR}. "
        "Inspect or preserve its contents before rerunning."
    )

OUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 75)
print("BRAIN TUMOR SEGMENTATION - FOUR MODEL VALIDATION")
print("=" * 75)

print("Split:", args.split)
print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Patch size:", args.patch_size)
print("Overlap:", args.overlap)
print("Segmentation threshold:", args.threshold)
print("Failure Dice threshold:", args.failure_dice)
print("Frozen reliability failure-score threshold:",
      FAILURE_SCORE_THRESHOLD)
print("Output directory:", OUT_DIR)


# ============================================================
# 5. CHECKPOINT LOADING UTILITIES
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


def get_model_state(checkpoint, checkpoint_path):

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"'model_state_dict' missing from checkpoint: "
            f"{checkpoint_path}"
        )

    return checkpoint["model_state_dict"]


# ============================================================
# 6. LOAD BASELINE MODEL
# ============================================================

def load_baseline_model():

    print("\nLoading baseline 3D U-Net...")

    model = UNet3D(
        in_channels=4,
        out_channels=3
    )

    checkpoint = load_checkpoint(
        BASELINE_CHECKPOINT
    )

    model.load_state_dict(
        get_model_state(
            checkpoint,
            BASELINE_CHECKPOINT
        ),
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("Baseline model loaded successfully.")

    return model


# ============================================================
# 7. LOAD SHARED BACKBONE AND PROMPT BANK
# ============================================================

def load_shared_backbone_and_prompts():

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

    print("Stage 1 backbone loaded.")

    print("\nLoading Stage 2 prompt bank...")

    prompts = CrossModalityPromptBank()

    prompt_checkpoint = load_checkpoint(
        PROMPT_CHECKPOINT
    )

    if "prompt_state_dict" not in prompt_checkpoint:
        raise KeyError(
            "'prompt_state_dict' missing from Stage 2 checkpoint."
        )

    prompts.load_state_dict(
        prompt_checkpoint["prompt_state_dict"],
        strict=True
    )

    print("Stage 2 prompt bank loaded.")

    return backbone, prompts


# ============================================================
# 8. LOAD PROPOSED RELIABILITY-AWARE MODEL
# ============================================================

def load_proposed_model():

    print("\nLoading proposed reliability-aware model...")

    backbone, prompts = load_shared_backbone_and_prompts()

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
        "Stage 3 checkpoint epoch:",
        stage3_checkpoint.get("epoch")
    )

    print(
        "Stage 3 best validation Dice:",
        stage3_checkpoint.get("best_val_dice")
    )

    return model


# ============================================================
# 9. LOAD ET-WEIGHTED RELIABILITY-AWARE MODEL
# ============================================================

def load_etweighted_model():

    print("\nLoading ET-weighted reliability-aware model...")

    backbone, prompts = load_shared_backbone_and_prompts()

    model = ReliabilityAwareSegmenter(
        backbone,
        prompts
    )

    checkpoint = load_checkpoint(
        ET_WEIGHTED_CHECKPOINT
    )

    if checkpoint.get("experiment") != "stage3_etweighted":
        raise ValueError(
            "Checkpoint metadata does not identify "
            "the stage3_etweighted experiment."
        )

    class_weights = tuple(
        checkpoint.get("segmentation_class_weights", ())
    )

    if class_weights != (1.0, 1.0, 1.5):
        raise ValueError(
            "Unexpected ET-weighted class weights: "
            f"{class_weights}"
        )

    model.load_state_dict(
        get_model_state(
            checkpoint,
            ET_WEIGHTED_CHECKPOINT
        ),
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("ET-weighted model loaded successfully.")
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Best validation Dice:", checkpoint.get("best_val_dice"))
    print("Segmentation class weights:", class_weights)

    return model


# ============================================================
# 10. LOAD ABLATION MODEL
# ============================================================

def load_ablation_model():

    print("\nLoading MC-Prompt ablation model...")

    backbone, prompts = load_shared_backbone_and_prompts()

    model = ReliabilityAwareSegmenter(
        backbone,
        prompts
    )

    ablation_checkpoint = load_checkpoint(
        ABLATION_CHECKPOINT
    )

    # Confirm that this is the intended ablation checkpoint.
    if ablation_checkpoint.get("reliability_loss_used") is not False:

        raise ValueError(
            "Ablation checkpoint does not confirm that "
            "reliability supervision was disabled."
        )

    model.load_state_dict(
        get_model_state(
            ablation_checkpoint,
            ABLATION_CHECKPOINT
        ),
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("Ablation model loaded successfully.")

    print(
        "Ablation checkpoint epoch:",
        ablation_checkpoint.get("epoch")
    )

    print(
        "Ablation best validation Dice:",
        ablation_checkpoint.get("best_val_dice")
    )

    print(
        "Reliability supervision used:",
        ablation_checkpoint.get("reliability_loss_used")
    )

    return model


# ============================================================
# 11. ALL 15 NON-EMPTY MRI MODALITY COMBINATIONS
# ============================================================

def get_all_combinations():

    return [
        combo
        for n in range(1, 5)
        for combo in itertools.combinations(range(4), n)
    ]


COMBINATIONS = get_all_combinations()

print(
    "\nNumber of modality combinations:",
    len(COMBINATIONS)
)


# ============================================================
# 12. SLIDING-WINDOW UTILITIES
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


def prepare_input(image_np, modality_indices, patch):

    """
    Input image shape: (4, X, Y, Z)

    Missing MRI modalities are set to zero.

    Returns:
        x: padded image tensor
        modality_mask: (1, 4)
        original_shape: original spatial dimensions
    """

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

    # Remove missing modalities.
    x = x * modality_mask.cpu()[:, :, None, None, None]

    original_shape = tuple(x.shape[2:])

    # Padding order: W, H, D.
    pad_d = max(0, patch - original_shape[0])
    pad_h = max(0, patch - original_shape[1])
    pad_w = max(0, patch - original_shape[2])

    x = F.pad(
        x,
        (0, pad_w, 0, pad_h, 0, pad_d)
    )

    return x, modality_mask, original_shape


# ============================================================
# 13. SLIDING-WINDOW INFERENCE
# ============================================================

def sliding_window_inference(
    model,
    image_np,
    modality_indices,
    model_type="baseline"
):

    """
    model_type:
        baseline   = ordinary 3D U-Net
        ablation   = MC-Prompt without reliability supervision
        proposed   = original reliability-aware MC-Prompt
        etweighted = ET-weighted reliability-aware MC-Prompt

    Returns:
        segmentation probabilities: (3, X, Y, Z)
        reliability map: (X, Y, Z), or None
    """

    if model_type not in [
        "baseline",
        "ablation",
        "proposed",
        "etweighted"
    ]:
        raise ValueError(
            f"Unknown model_type: {model_type}"
        )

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

    d_starts = get_starts(
        depth, patch, stride
    )

    h_starts = get_starts(
        height, patch, stride
    )

    w_starts = get_starts(
        width, patch, stride
    )

    prediction_sum = torch.zeros(
        1,
        3,
        depth,
        height,
        width,
        dtype=torch.float32
    )

    if model_type in ("proposed", "etweighted"):

        reliability_sum = torch.zeros(
            1,
            1,
            depth,
            height,
            width,
            dtype=torch.float32
        )

    else:
        reliability_sum = None

    count = torch.zeros(
        1,
        1,
        depth,
        height,
        width,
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

                    # ----------------------------------------
                    # BASELINE MODEL
                    # ----------------------------------------

                    if model_type == "baseline":

                        logits = model(crop)

                        probabilities = torch.sigmoid(
                            logits
                        ).cpu()

                    # ----------------------------------------
                    # ABLATION MODEL
                    # ----------------------------------------

                    elif model_type == "ablation":

                        output = model(
                            crop,
                            modality_mask
                        )

                        logits = output[
                            "segmentation_logits"
                        ]

                        probabilities = torch.sigmoid(
                            logits
                        ).cpu()

                        # Reliability output is intentionally
                        # ignored in the ablation experiment.

                    # ----------------------------------------
                    # PROPOSED MODEL
                    # ----------------------------------------

                    else:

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

                        reliability_sum[
                            :,
                            :,
                            d:d + patch,
                            h:h + patch,
                            w:w + patch
                        ] += reliability

                    # ----------------------------------------
                    # ACCUMULATE SEGMENTATION PREDICTIONS
                    # ----------------------------------------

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

    # Average overlapping patches.
    prediction = (
        prediction_sum / count.clamp_min(1.0)
    )

    prediction = prediction[
        0,
        :,
        :original_shape[0],
        :original_shape[1],
        :original_shape[2]
    ].numpy()

    # Reliability map is produced only for the proposed model.
    if model_type in ("proposed", "etweighted"):

        reliability_map = (
            reliability_sum / count.clamp_min(1.0)
        )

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
# 14. SEGMENTATION METRICS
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


def iou_score(prediction, truth):

    prediction = prediction.astype(bool)
    truth = truth.astype(bool)

    intersection = np.logical_and(
        prediction,
        truth
    ).sum()

    union = np.logical_or(
        prediction,
        truth
    ).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


def hd95_score(prediction, truth, spacing):

    """
    Symmetric 95th-percentile Hausdorff distance.

    Returns distance in mm when spacing is in mm.

    If exactly one mask is empty, HD95 is undefined
    and NaN is returned.
    """

    prediction = prediction.astype(bool)
    truth = truth.astype(bool)

    if not prediction.any() and not truth.any():
        return 0.0

    if not prediction.any() or not truth.any():
        return float("nan")

    structure = np.ones(
        (3, 3, 3),
        dtype=bool
    )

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

    distances_pred_to_truth = (
        distance_to_truth[pred_surface]
    )

    distances_truth_to_pred = (
        distance_to_prediction[truth_surface]
    )

    distances = np.concatenate(
        [
            distances_pred_to_truth,
            distances_truth_to_pred
        ]
    )

    if distances.size == 0:
        return float("nan")

    return float(
        np.percentile(distances, 95)
    )


def calculate_segmentation_metrics(
    prediction_probabilities,
    truth,
    spacing
):

    prediction = (
        prediction_probabilities >= args.threshold
    )

    truth = truth > 0

    region_names = [
        "WT",
        "TC",
        "ET"
    ]

    results = {}

    dice_values = []
    iou_values = []
    hd95_values = []

    for index, region in enumerate(region_names):

        pred_region = prediction[index]
        true_region = truth[index]

        dice = dice_score(
            pred_region,
            true_region
        )

        iou = iou_score(
            pred_region,
            true_region
        )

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

    results["mean_Dice"] = float(
        np.mean(dice_values)
    )

    results["mean_IoU"] = float(
        np.mean(iou_values)
    )

    # Ignore undefined HD95 cases.
    finite_hd95 = [
        value
        for value in hd95_values
        if np.isfinite(value)
    ]

    results["mean_HD95_mm"] = (
        float(np.mean(finite_hd95))
        if finite_hd95
        else float("nan")
    )

    return results, prediction


# ============================================================
# 15. RELIABILITY METRICS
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


def calculate_reliability_metrics(
    reliability_map,
    prediction,
    truth
):

    """
    Reliability target:
    Fractional correctness across WT, TC and ET.

    Two different ROIs are used:

    1. GT_OR_PRED:
       Ground-truth WT OR predicted WT.
       Used for Brier, ECE and the established
       ROI reliability mean.

    2. PRED_ONLY:
       Predicted WT only.
       Used for deployment-compatible failure scoring.
       Does not require ground truth to define the ROI.

    Empty predicted-only ROI is reported as invalid.
    No full-volume fallback is used for failure scoring.
    """

    truth_bool = truth > 0

    # Correctness for each of the three regions.
    # Result is fractional: 0, 1/3, 2/3 or 1.
    voxel_correctness = (
        prediction == truth_bool
    ).mean(axis=0).astype(np.float32)

    # --------------------------------------------------------
    # ROI 1: GROUND-TRUTH WT OR PREDICTED WT
    # --------------------------------------------------------

    gt_or_pred_roi = (
        truth_bool[0]
        | prediction[0]
    )

    # Preserve the original fallback for the established
    # Brier/ECE calculation.
    if not gt_or_pred_roi.any():

        gt_or_pred_roi = np.ones_like(
            reliability_map,
            dtype=bool
        )

    confidence = reliability_map[gt_or_pred_roi]
    correctness = voxel_correctness[gt_or_pred_roi]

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

    # --------------------------------------------------------
    # ROI 2: PREDICTED WT ONLY
    # --------------------------------------------------------

    pred_only_roi = prediction[0].astype(bool)

    pred_only_empty = not pred_only_roi.any()

    if pred_only_empty:

        pred_only_mean_reliability = float("nan")
        pred_only_voxels = 0

    else:

        pred_only_confidence = reliability_map[
            pred_only_roi
        ]

        pred_only_mean_reliability = float(
            pred_only_confidence.mean()
        )

        pred_only_voxels = int(
            pred_only_roi.sum()
        )

    return {
        "reliability_Brier": brier,
        "reliability_ECE": ece,
        "mean_reliability_ROI": mean_reliability,
        "mean_reliability_PRED_ONLY": (
            pred_only_mean_reliability
        ),
        "pred_only_ROI_voxels": pred_only_voxels,
        "pred_only_ROI_empty": bool(pred_only_empty)
    }


# ============================================================
# 16. DATASET UTILITIES
# ============================================================

def load_patient(path):

    with np.load(path) as data:

        image = data["image"].astype(
            np.float32
        )

        truth = data["mask"].astype(
            np.uint8
        )

        if "spacing" in data:

            spacing = np.asarray(
                data["spacing"],
                dtype=np.float64
            ).reshape(-1)

        else:

            spacing = np.ones(
                3,
                dtype=np.float64
            )

    if image.ndim != 4 or image.shape[0] != 4:

        raise ValueError(
            f"Unexpected image shape in {path}: "
            f"{image.shape}"
        )

    if truth.ndim != 4 or truth.shape[0] != 3:

        raise ValueError(
            f"Unexpected mask shape in {path}: "
            f"{truth.shape}"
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
# 17. CSV UTILITIES
# ============================================================

def write_csv(path, rows):

    if not rows:
        raise RuntimeError(
            f"No rows to write: {path}"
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
# 18. AGGREGATE RESULTS
# ============================================================

def aggregate_results(rows):

    summary = []

    models = [
        "Baseline_3D_UNet",
        "MC_Prompt_Without_Reliability",
        "Proposed_Reliability_Aware",
        "ET_Weighted_Reliability_Aware"
    ]

    metric_names = [

        "WT_Dice",
        "TC_Dice",
        "ET_Dice",
        "mean_Dice",

        "WT_IoU",
        "TC_IoU",
        "ET_IoU",
        "mean_IoU",

        "WT_HD95_mm",
        "TC_HD95_mm",
        "ET_HD95_mm",
        "mean_HD95_mm",

        "reliability_Brier",
        "reliability_ECE",
        "mean_reliability_ROI",
        "mean_reliability_PRED_ONLY",
        "pred_only_ROI_voxels"
    ]

    for model_name in models:

        for combo in COMBINATIONS:

            label = "+".join(
                MODALITIES[index]
                for index in combo
            )

            selected = [
                row
                for row in rows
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

                    item[metric + "_mean"] = float(
                        values.mean()
                    )

                    item[metric + "_std"] = (
                        float(values.std(ddof=1))
                        if values.size > 1
                        else 0.0
                    )

                    item[metric + "_valid_n"] = int(
                        values.size
                    )

                else:

                    item[metric + "_mean"] = float("nan")
                    item[metric + "_std"] = float("nan")
                    item[metric + "_valid_n"] = 0

            summary.append(item)

    return summary


# ============================================================
# 19. FAILURE DETECTION SUMMARY
# ============================================================

def calculate_failure_detection_summary(
    all_failure_labels,
    failure_labels,
    failure_scores,
    empty_pred_only_roi_count
):

    """
    Failure label:
        Proposed mean Dice < args.failure_dice

    Failure score:
        1 - predicted-only mean reliability

    Classification threshold:
        Frozen validation-derived FAILURE_SCORE_THRESHOLD

    Empty predicted-only ROIs are excluded from reliability
    classification because their predicted-only reliability
    score is undefined. They remain included in segmentation
    evaluation and in the total scenario count.
    """

    all_labels = np.asarray(
        all_failure_labels,
        dtype=int
    )

    labels = np.asarray(
        failure_labels,
        dtype=int
    )

    scores = np.asarray(
        failure_scores,
        dtype=np.float64
    )

    if len(labels) != len(scores):
        raise RuntimeError(
            "Failure label and score counts do not match."
        )

    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "Non-finite failure scores found."
        )

    result = {

        "split": args.split,

        "failure_dice_threshold": args.failure_dice,

        "failure_definition": (
            "Proposed model mean Dice < "
            f"{args.failure_dice}"
        ),

        "failure_score_definition": (
            "1 - mean predicted reliability "
            "inside predicted-only WT ROI"
        ),

        "failure_score_threshold": (
            FAILURE_SCORE_THRESHOLD
        ),

        "failure_classification_rule": (
            "Predicted failure if failure score >= "
            f"{FAILURE_SCORE_THRESHOLD}"
        ),

        "total_scenarios": int(
            len(all_labels)
        ),

        "total_actual_failures": int(
            all_labels.sum()
        ),

        "total_actual_non_failures": int(
            len(all_labels) - all_labels.sum()
        ),

        "valid_reliability_scenarios": int(
            len(labels)
        ),

        "empty_pred_only_ROI_scenarios": int(
            empty_pred_only_roi_count
        ),

        "failure_AUROC": float("nan"),

        "failure_AUPRC": float("nan"),

        "true_positives": 0,
        "true_negatives": 0,
        "false_positives": 0,
        "false_negatives": 0,

        "sensitivity": float("nan"),
        "specificity": float("nan"),
        "precision": float("nan"),
        "F1_score": float("nan"),
        "accuracy": float("nan"),
        "balanced_accuracy": float("nan")
    }

    if len(labels) == 0:

        print(
            "\nFailure detection unavailable: "
            "no valid predicted-only reliability ROIs."
        )

        return result

    # --------------------------------------------------------
    # AUROC AND AUPRC
    # --------------------------------------------------------

    if len(np.unique(labels)) == 2:

        result["failure_AUROC"] = float(
            roc_auc_score(
                labels,
                scores
            )
        )

        result["failure_AUPRC"] = float(
            average_precision_score(
                labels,
                scores
            )
        )

    else:

        print(
            "\nAUROC/AUPRC unavailable: "
            "only one actual failure class was observed."
        )

    # --------------------------------------------------------
    # CLASSIFICATION USING FROZEN VALIDATION THRESHOLD
    # --------------------------------------------------------

    predicted_failures = (
        scores >= FAILURE_SCORE_THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted_failures,
        labels=[0, 1]
    ).ravel()

    sensitivity = recall_score(
        labels,
        predicted_failures,
        zero_division=0
    )

    specificity = (
        float(tn / (tn + fp))
        if (tn + fp) > 0
        else float("nan")
    )

    precision = precision_score(
        labels,
        predicted_failures,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predicted_failures,
        zero_division=0
    )

    accuracy = accuracy_score(
        labels,
        predicted_failures
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            labels,
            predicted_failures
        )
        if len(np.unique(labels)) == 2
        else float("nan")
    )

    result.update({

        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),

        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "F1_score": float(f1),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy)
    })

    print("\nFailure detection results:")
    print("-" * 55)

    print("Valid reliability scenarios:", len(labels))
    print("Actual failures:", int(labels.sum()))
    print("Predicted failures:", int(predicted_failures.sum()))

    print("Failure score threshold:", FAILURE_SCORE_THRESHOLD)

    print("AUROC:", result["failure_AUROC"])
    print("AUPRC:", result["failure_AUPRC"])

    print("TP:", tp)
    print("TN:", tn)
    print("FP:", fp)
    print("FN:", fn)

    print("Sensitivity:", sensitivity)
    print("Specificity:", specificity)
    print("Precision:", precision)
    print("F1-score:", f1)
    print("Accuracy:", accuracy)
    print("Balanced accuracy:", balanced_accuracy)

    return result


# ============================================================
# 20. MAIN EVALUATION
# ============================================================

def main():

    print("\nLoading all four models...")

    baseline_model = load_baseline_model()

    ablation_model = load_ablation_model()

    proposed_model = load_proposed_model()

    etweighted_model = load_etweighted_model()

    data_dir = (
        ROOT / "data/processed" / args.split
    )

    patient_files = sorted(
        data_dir.glob("*.npz")
    )

    if not patient_files:

        raise FileNotFoundError(
            f"No patient NPZ files found in {data_dir}"
        )

    print("\nPatients found:", len(patient_files))
    print("Models evaluated: 4")

    print(
        "Model evaluations per patient:",
        4 * len(COMBINATIONS)
    )

    print(
        "Total patient/model/scenario evaluations:",
        len(patient_files)
        * 4
        * len(COMBINATIONS)
    )

    rows = []

    # All scenario labels are retained for overall failure counts.
    all_failure_labels = []

    # Only scenarios with a valid predicted-only ROI are used
    # for reliability-based failure detection.
    failure_labels = []
    failure_scores = []

    empty_pred_only_roi_count = 0

    total_scenarios = (
        len(patient_files)
        * len(COMBINATIONS)
    )

    completed_scenarios = 0

    for patient_index, patient_path in enumerate(
        patient_files,
        1
    ):

        patient_id = patient_path.stem

        print(
            f"\nPatient [{patient_index}/{len(patient_files)}]: "
            f"{patient_id}"
        )

        image, truth, spacing = load_patient(
            patient_path
        )

        for combo in COMBINATIONS:

            modality_label = "+".join(
                MODALITIES[index]
                for index in combo
            )

            completed_scenarios += 1

            print(
                f"  Scenario "
                f"[{completed_scenarios}/{total_scenarios}]: "
                f"{modality_label}"
            )

            # =================================================
            # MODEL 1: BASELINE 3D U-NET
            # =================================================

            baseline_probabilities, _ = (
                sliding_window_inference(
                    baseline_model,
                    image,
                    combo,
                    model_type="baseline"
                )
            )

            baseline_metrics, _ = (
                calculate_segmentation_metrics(
                    baseline_probabilities,
                    truth,
                    spacing
                )
            )

            baseline_row = {
                "patient_id": patient_id,
                "model": "Baseline_3D_UNet",
                "modalities": modality_label,
                "num_modalities": len(combo)
            }

            baseline_row.update(
                baseline_metrics
            )

            baseline_row.update({
                "reliability_Brier": float("nan"),
                "reliability_ECE": float("nan"),
                "mean_reliability_ROI": float("nan"),
                "mean_reliability_PRED_ONLY": float("nan"),
                "pred_only_ROI_voxels": 0,
                "pred_only_ROI_empty": True
            })

            rows.append(baseline_row)

            # =================================================
            # MODEL 2: ABLATION WITHOUT RELIABILITY SUPERVISION
            # =================================================

            ablation_probabilities, _ = (
                sliding_window_inference(
                    ablation_model,
                    image,
                    combo,
                    model_type="ablation"
                )
            )

            ablation_metrics, _ = (
                calculate_segmentation_metrics(
                    ablation_probabilities,
                    truth,
                    spacing
                )
            )

            ablation_row = {
                "patient_id": patient_id,
                "model": "MC_Prompt_Without_Reliability",
                "modalities": modality_label,
                "num_modalities": len(combo)
            }

            ablation_row.update(
                ablation_metrics
            )

            # The reliability head was not trained in this model.
            # Do not report its output as meaningful reliability.
            ablation_row.update({
                "reliability_Brier": float("nan"),
                "reliability_ECE": float("nan"),
                "mean_reliability_ROI": float("nan"),
                "mean_reliability_PRED_ONLY": float("nan"),
                "pred_only_ROI_voxels": 0,
                "pred_only_ROI_empty": True
            })

            rows.append(ablation_row)

            # =================================================
            # MODEL 3: PROPOSED RELIABILITY-AWARE MODEL
            # =================================================

            proposed_probabilities, reliability_map = (
                sliding_window_inference(
                    proposed_model,
                    image,
                    combo,
                    model_type="proposed"
                )
            )

            proposed_metrics, proposed_prediction = (
                calculate_segmentation_metrics(
                    proposed_probabilities,
                    truth,
                    spacing
                )
            )

            reliability_metrics = (
                calculate_reliability_metrics(
                    reliability_map,
                    proposed_prediction,
                    truth
                )
            )

            proposed_row = {
                "patient_id": patient_id,
                "model": "Proposed_Reliability_Aware",
                "modalities": modality_label,
                "num_modalities": len(combo)
            }

            proposed_row.update(
                proposed_metrics
            )

            proposed_row.update(
                reliability_metrics
            )

            rows.append(proposed_row)

            # =================================================
            # MODEL 4: ET-WEIGHTED RELIABILITY-AWARE MODEL
            # =================================================

            etweighted_probabilities, etweighted_reliability_map = (
                sliding_window_inference(
                    etweighted_model,
                    image,
                    combo,
                    model_type="etweighted"
                )
            )

            etweighted_metrics, etweighted_prediction = (
                calculate_segmentation_metrics(
                    etweighted_probabilities,
                    truth,
                    spacing
                )
            )

            etweighted_reliability_metrics = (
                calculate_reliability_metrics(
                    etweighted_reliability_map,
                    etweighted_prediction,
                    truth
                )
            )

            etweighted_row = {
                "patient_id": patient_id,
                "model": "ET_Weighted_Reliability_Aware",
                "modalities": modality_label,
                "num_modalities": len(combo)
            }

            etweighted_row.update(
                etweighted_metrics
            )

            etweighted_row.update(
                etweighted_reliability_metrics
            )

            rows.append(etweighted_row)

            # ET-weighted reliability metrics are reported
            # independently. The original proposed-model
            # failure threshold is not applied to this model.

            # =================================================
            # FAILURE DETECTION
            # =================================================

            # Ground-truth failure label is based on segmentation.
            is_failure = (
                proposed_metrics["mean_Dice"]
                < args.failure_dice
            )

            all_failure_labels.append(
                int(is_failure)
            )

            # Failure score uses predicted-only ROI reliability.
            pred_only_reliability = (
                reliability_metrics[
                    "mean_reliability_PRED_ONLY"
                ]
            )

            if np.isfinite(pred_only_reliability):

                failure_score = (
                    1.0 - pred_only_reliability
                )

                failure_labels.append(
                    int(is_failure)
                )

                failure_scores.append(
                    float(failure_score)
                )

            else:

                empty_pred_only_roi_count += 1

                print(
                    "    WARNING: Predicted-only WT ROI is empty. "
                    "This scenario is excluded from reliability "
                    "failure classification."
                )

        # =====================================================
        # SAVE INTERMEDIATE PROGRESS AFTER EACH PATIENT
        # =====================================================

        if rows:

            write_csv(
                OUT_DIR
                / "patient_scenario_metrics_progress.csv",
                rows
            )

    # ========================================================
    # 21. SAVE FINAL PATIENT-LEVEL RESULTS
    # ========================================================

    patient_csv = (
        OUT_DIR / "patient_scenario_metrics.csv"
    )

    write_csv(
        patient_csv,
        rows
    )

    # ========================================================
    # 22. SAVE SUMMARY BY MODEL AND MODALITY
    # ========================================================

    summary = aggregate_results(
        rows
    )

    summary_csv = (
        OUT_DIR / "summary_by_model_and_modality.csv"
    )

    write_csv(
        summary_csv,
        summary
    )

    # ========================================================
    # 23. FAILURE DETECTION SUMMARY
    # ========================================================

    failure_result = (
        calculate_failure_detection_summary(
            all_failure_labels,
            failure_labels,
            failure_scores,
            empty_pred_only_roi_count
        )
    )

    failure_json = (
        OUT_DIR / "failure_detection_summary.json"
    )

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

    print("\nSaved:", failure_json)

    # ========================================================
    # 24. FINAL CHECKS AND SUMMARY
    # ========================================================

    expected_rows = (
        len(patient_files)
        * len(COMBINATIONS)
        * 4
    )

    expected_scenarios = (
        len(patient_files)
        * len(COMBINATIONS)
    )

    print("\n" + "=" * 75)
    print("FOUR-MODEL ET-WEIGHTED VALIDATION COMPLETED")
    print("=" * 75)

    print("Split:", args.split)
    print("Patients evaluated:", len(patient_files))
    print("Modality combinations:", len(COMBINATIONS))
    print("Models evaluated: 4")

    print("Expected rows:", expected_rows)
    print("Actual rows:", len(rows))

    print(
        "Expected patient/modality scenarios:",
        expected_scenarios
    )

    print(
        "Actual patient/modality scenarios:",
        len(all_failure_labels)
    )

    print(
        "Valid predicted-only reliability scenarios:",
        len(failure_labels)
    )

    print(
        "Empty predicted-only ROI scenarios:",
        empty_pred_only_roi_count
    )

    if len(rows) != expected_rows:

        print(
            "WARNING: Actual row count does not match "
            "the expected row count."
        )

    else:

        print(
            "Row count verification: PASSED"
        )

    if len(all_failure_labels) != expected_scenarios:

        print(
            "WARNING: Failure-label scenario count does not match "
            "the expected scenario count."
        )

    else:

        print(
            "Failure-label scenario verification: PASSED"
        )

    print("\nOutput files:")

    print(patient_csv)
    print(summary_csv)
    print(failure_json)

    print("\nImportant:")
    print("- These are full-volume evaluation results.")
    print("- All four models use the same patients.")
    print("- All four models use the same 15 MRI combinations.")
    print("- Ablation reliability metrics are intentionally omitted.")
    print("- ET-weighted reliability metrics are evaluated separately.")
    print("- Original failure detection applies only to the original proposed model.")
    print("- The original failure threshold is not transferred to the ET-weighted model.")
    print("- This comparison is validation-only.")
    print("- Brier and ECE retain the original GT-or-predicted WT ROI.")
    print("- Failure scoring uses predicted-only WT ROI.")
    print("- The reliability failure-score threshold is frozen from validation.")
    print("- Empty predicted-only ROIs are excluded from reliability classification.")
    print("- Test-set results must remain untouched until decisions are frozen.")
    print("- HD95 is reported in mm using saved voxel spacing.")


# ============================================================
# 25. RUN
# ============================================================

if __name__ == "__main__":
    main()
