"""
Full-volume validation evaluator for the hybrid reliability-aware model.

Run from the project root:
    python src/evaluation/evaluate_hybrid.py

This evaluator intentionally uses the validation split only. It does not
modify evaluate_all_combinations.py or any existing evaluation outputs.
"""

from pathlib import Path
import argparse
import csv
import json
import itertools
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, binary_erosion
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.unet3d import UNet3D
from src.models.modality_prompt import (
    CrossModalityPromptBank,
    MODALITIES,
)
from src.models.hybrid_reliability_fusion import (
    HybridReliabilityAwareSegmenter,
)


# ============================================================
# 1. ARGUMENTS AND CONFIGURATION
# ============================================================

parser = argparse.ArgumentParser(
    description="Full-volume validation of the hybrid reliability-aware model."
)

# Deliberately restrict this first evaluation to validation.
# Do not use the test set until model selection and protocol are frozen.
parser.add_argument(
    "--split",
    choices=["val"],
    default="val",
    help="Evaluation split. This script is restricted to validation.",
)
parser.add_argument("--patch-size", type=int, default=128)
parser.add_argument("--overlap", type=float, default=0.5)
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--failure-dice", type=float, default=0.70)
parser.add_argument(
    "--device",
    choices=["auto", "cuda", "cpu"],
    default="auto",
)
args = parser.parse_args()

if args.patch_size <= 0:
    raise ValueError("--patch-size must be positive.")
if not 0.0 <= args.overlap < 1.0:
    raise ValueError("--overlap must be in [0, 1).")
if not 0.0 < args.threshold < 1.0:
    raise ValueError("--threshold must be in (0, 1).")

if args.device == "cuda":
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    DEVICE = torch.device("cuda")
elif args.device == "cpu":
    DEVICE = torch.device("cpu")
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATCH_SIZE = args.patch_size
OVERLAP = args.overlap
STRIDE = max(1, int(PATCH_SIZE * (1.0 - OVERLAP)))

BACKBONE_CHECKPOINT = (
    ROOT / "checkpoints/mc_prompt/backbone/best.pth"
)
PROMPT_CHECKPOINT = (
    ROOT / "checkpoints/mc_prompt/stage2/best.pth"
)
HYBRID_CHECKPOINT = (
    ROOT / "checkpoints/mc_prompt/hybrid/best.pth"
)

OUT_DIR = ROOT / "results/evaluation" / f"{args.split}_hybrid"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COMBINATIONS = [
    combo
    for count in range(1, 5)
    for combo in itertools.combinations(range(4), count)
]

MODEL_NAME = "Hybrid_Reliability_Aware"


# ============================================================
# 2. CHECKPOINT LOADING UTILITIES
# ============================================================

def load_checkpoint(path):
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        # Compatibility with PyTorch versions without weights_only.
        checkpoint = torch.load(path, map_location="cpu")

    return checkpoint


def collect_tensor_state_dicts(obj, path="checkpoint"):
    """
    Recursively collect dictionaries that look like state dictionaries.
    This supports common checkpoint layouts without assuming one key name.
    """
    found = []

    if isinstance(obj, dict):
        tensor_items = {
            key: value
            for key, value in obj.items()
            if isinstance(key, str) and torch.is_tensor(value)
        }

        if tensor_items:
            found.append((path, tensor_items))

        for key, value in obj.items():
            if isinstance(value, dict):
                found.extend(
                    collect_tensor_state_dicts(
                        value,
                        f"{path}.{key}",
                    )
                )

    return found


def transformed_state_candidates(state):
    """
    Produce common prefix-stripped versions of a state dictionary.
    """
    candidates = [("unchanged", state)]

    prefixes = (
        "module.",
        "model.",
        "backbone.",
        "prompt_bank.",
        "model.backbone.",
        "model.prompt_bank.",
    )

    for prefix in prefixes:
        if state and all(key.startswith(prefix) for key in state):
            stripped = {
                key[len(prefix):]: value
                for key, value in state.items()
            }
            candidates.append((f"strip:{prefix}", stripped))

    # Handle combinations such as module.backbone.*.
    changed = True
    current = state
    applied = []

    while changed:
        changed = False
        for prefix in prefixes:
            if current and all(key.startswith(prefix) for key in current):
                current = {
                    key[len(prefix):]: value
                    for key, value in current.items()
                }
                applied.append(prefix)
                changed = True
                break

    if applied:
        candidates.append(
            ("strip-chain:" + "+".join(applied), current)
        )

    return candidates


def load_matching_state(model, checkpoint_path, description):
    """
    Find a checkpoint state dictionary whose keys exactly match the target
    module after common prefix removal. Fail loudly if there is no exact match.
    """
    checkpoint = load_checkpoint(checkpoint_path)
    target = model.state_dict()
    target_keys = set(target.keys())

    candidates = collect_tensor_state_dicts(checkpoint)

    best = None
    best_score = -1

    for source_name, state in candidates:
        for transform_name, transformed in transformed_state_candidates(state):
            keys = set(transformed.keys())
            overlap = len(keys & target_keys)
            exact = keys == target_keys

            score = overlap
            if exact:
                score += 1_000_000

            if score > best_score:
                best_score = score
                best = (
                    source_name,
                    transform_name,
                    transformed,
                    exact,
                    keys - target_keys,
                    target_keys - keys,
                )

    if best is None:
        raise RuntimeError(
            f"Could not find a tensor state dictionary in {checkpoint_path}"
        )

    source_name, transform_name, state, exact, unexpected, missing = best

    if not exact:
        raise RuntimeError(
            f"Checkpoint keys do not exactly match {description}.\n"
            f"Checkpoint: {checkpoint_path}\n"
            f"Selected state: {source_name} ({transform_name})\n"
            f"Matching keys: {len(set(state) & target_keys)}/{len(target_keys)}\n"
            f"Missing keys (first 20): {sorted(missing)[:20]}\n"
            f"Unexpected keys (first 20): {sorted(unexpected)[:20]}\n"
            "Do not continue with a partially loaded model. Inspect the "
            "checkpoint-saving code and adapt the loader explicitly."
        )

    model.load_state_dict(state, strict=True)
    print(
        f"Loaded {description}: {checkpoint_path.name} "
        f"[{source_name}; {transform_name}]"
    )
    return checkpoint


# ============================================================
# 3. MODEL LOADING
# ============================================================

def load_hybrid_model():
    print("\nLoading pretrained backbone...")
    backbone = UNet3D()

    backbone_checkpoint = load_matching_state(
        backbone,
        BACKBONE_CHECKPOINT,
        "Stage 1 backbone",
    )

    print("\nLoading cross-modality prompt bank...")
    prompt_bank = CrossModalityPromptBank()

    prompt_checkpoint = load_matching_state(
        prompt_bank,
        PROMPT_CHECKPOINT,
        "Stage 2 prompt bank",
    )

    print("\nBuilding hybrid reliability-aware model...")
    model = HybridReliabilityAwareSegmenter(
        backbone=backbone,
        prompt_bank=prompt_bank,
    )

    hybrid_checkpoint = load_matching_state(
        model,
        HYBRID_CHECKPOINT,
        "hybrid model",
    )

    model = model.to(DEVICE)
    model.eval()

    print("Device:", DEVICE)

    if isinstance(hybrid_checkpoint, dict):
        for key in ("epoch", "best_val_dice", "best_val_loss"):
            if key in hybrid_checkpoint:
                print(f"Hybrid checkpoint {key}: {hybrid_checkpoint[key]}")

    return model


# ============================================================
# 4. MODALITY COMBINATIONS AND SLIDING-WINDOW HELPERS
# ============================================================

def get_starts(length, patch, stride):
    if length <= patch:
        return [0]

    starts = list(range(0, length - patch + 1, stride))

    final_start = length - patch
    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def prepare_input(image_np, modality_indices, patch):
    """
    image_np: (4, X, Y, Z)
    Returns padded tensor (1,4,D,H,W), modality mask (1,4),
    and original spatial dimensions.
    """
    image_tensor = torch.from_numpy(
        image_np.astype(np.float32, copy=False)
    ).unsqueeze(0)

    modality_mask = torch.zeros(
        (1, 4),
        dtype=torch.float32,
        device=DEVICE,
    )
    modality_mask[:, list(modality_indices)] = 1.0

    image_tensor = image_tensor.to(DEVICE)
    image_tensor = image_tensor * modality_mask.view(1, 4, 1, 1, 1)

    original_shape = tuple(image_tensor.shape[2:])

    pad_x = max(0, patch - original_shape[0])
    pad_y = max(0, patch - original_shape[1])
    pad_z = max(0, patch - original_shape[2])

    if pad_x or pad_y or pad_z:
        image_tensor = F.pad(
            image_tensor,
            (0, pad_z, 0, pad_y, 0, pad_x),
            mode="constant",
            value=0.0,
        )

    return image_tensor, modality_mask, original_shape


@torch.inference_mode()
def sliding_window_inference(model, image_np, modality_indices):
    image_tensor, modality_mask, original_shape = prepare_input(
        image_np,
        modality_indices,
        PATCH_SIZE,
    )

    padded_shape = tuple(image_tensor.shape[2:])
    sx = get_starts(padded_shape[0], PATCH_SIZE, STRIDE)
    sy = get_starts(padded_shape[1], PATCH_SIZE, STRIDE)
    sz = get_starts(padded_shape[2], PATCH_SIZE, STRIDE)

    prediction_sum = torch.zeros(
        (1, 3, *padded_shape),
        dtype=torch.float32,
        device=DEVICE,
    )
    reliability_sum = torch.zeros(
        (1, 1, *padded_shape),
        dtype=torch.float32,
        device=DEVICE,
    )
    count = torch.zeros(
        (1, 1, *padded_shape),
        dtype=torch.float32,
        device=DEVICE,
    )

    observed_pathways = set()

    for x in sx:
        for y in sy:
            for z in sz:
                crop = image_tensor[
                    :,
                    :,
                    x:x + PATCH_SIZE,
                    y:y + PATCH_SIZE,
                    z:z + PATCH_SIZE,
                ]

                output = model(crop, modality_mask)

                probabilities = torch.sigmoid(
                    output["segmentation_logits"]
                )

                reliability = torch.sigmoid(
                    output["reliability_logits"]
                )

                observed_pathways.add(output["pathway"])

                prediction_sum[
                    :,
                    :,
                    x:x + PATCH_SIZE,
                    y:y + PATCH_SIZE,
                    z:z + PATCH_SIZE,
                ] += probabilities

                reliability_sum[
                    :,
                    :,
                    x:x + PATCH_SIZE,
                    y:y + PATCH_SIZE,
                    z:z + PATCH_SIZE,
                ] += reliability

                count[
                    :,
                    :,
                    x:x + PATCH_SIZE,
                    y:y + PATCH_SIZE,
                    z:z + PATCH_SIZE,
                ] += 1.0

    prediction = prediction_sum / count.clamp_min(1.0)
    reliability_map = reliability_sum / count.clamp_min(1.0)

    ox, oy, oz = original_shape

    prediction = prediction[
        0, :, :ox, :oy, :oz
    ].detach().cpu().numpy()

    reliability_map = reliability_map[
        0, 0, :ox, :oy, :oz
    ].detach().cpu().numpy()

    if len(observed_pathways) != 1:
        raise RuntimeError(
            f"Unexpected mixed pathways in one scenario: {observed_pathways}"
        )

    pathway = next(iter(observed_pathways))

    return prediction, reliability_map, pathway


# ============================================================
# 5. SEGMENTATION METRICS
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

    intersection = np.logical_and(prediction, truth).sum()
    union = np.logical_or(prediction, truth).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


def hd95_score(prediction, truth, spacing):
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
        border_value=0,
    )
    truth_surface = truth & ~binary_erosion(
        truth,
        structure=structure,
        border_value=0,
    )

    distance_to_truth = distance_transform_edt(
        ~truth_surface,
        sampling=spacing,
    )
    distance_to_prediction = distance_transform_edt(
        ~pred_surface,
        sampling=spacing,
    )

    distances = np.concatenate(
        [
            distance_to_truth[pred_surface],
            distance_to_prediction[truth_surface],
        ]
    )

    if distances.size == 0:
        return float("nan")

    return float(np.percentile(distances, 95))


def calculate_segmentation_metrics(
    prediction_probabilities,
    truth,
):
    prediction = prediction_probabilities >= args.threshold
    truth_bool = truth > 0

    region_names = ("WT", "TC", "ET")
    results = {}

    dice_values = []
    iou_values = []
    hd95_values = []

    for index, region in enumerate(region_names):
        pred_region = prediction[index]
        true_region = truth_bool[index]

        dice = dice_score(pred_region, true_region)
        iou = iou_score(pred_region, true_region)
        hd95 = hd95_score(
            pred_region,
            true_region,
            CURRENT_SPACING,
        )

        results[f"{region}_Dice"] = dice
        results[f"{region}_IoU"] = iou
        results[f"{region}_HD95_mm"] = hd95

        dice_values.append(dice)
        iou_values.append(iou)
        hd95_values.append(hd95)

    results["mean_Dice"] = float(np.mean(dice_values))
    results["mean_IoU"] = float(np.mean(iou_values))

    finite_hd95 = [
        value for value in hd95_values if np.isfinite(value)
    ]
    results["mean_HD95_mm"] = (
        float(np.mean(finite_hd95))
        if finite_hd95
        else float("nan")
    )

    return results, prediction


# ============================================================
# 6. RELIABILITY METRICS
# ============================================================

def ece_score(confidence, correctness, bins=15):
    confidence = np.asarray(confidence, dtype=np.float64).ravel()
    correctness = np.asarray(correctness, dtype=np.float64).ravel()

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
    truth,
):
    """
    Preserves the existing evaluator's definition:
    fractional correctness over WT/TC/ET, measured inside
    ground-truth WT OR predicted WT.
    """
    truth_bool = truth > 0

    voxel_correctness = (
        prediction == truth_bool
    ).mean(axis=0).astype(np.float32)

    roi = truth_bool[0] | prediction[0]

    if not roi.any():
        roi = np.ones_like(reliability_map, dtype=bool)

    confidence = reliability_map[roi]
    correctness = voxel_correctness[roi]

    brier = float(np.mean((confidence - correctness) ** 2))
    ece = ece_score(confidence, correctness)
    mean_reliability = float(confidence.mean())

    return {
        "reliability_Brier": brier,
        "reliability_ECE": ece,
        "mean_reliability_ROI": mean_reliability,
    }


# ============================================================
# 7. DATASET AND CSV UTILITIES
# ============================================================

def load_patient(path):
    with np.load(path) as data:
        image = data["image"].astype(np.float32)
        truth = data["mask"].astype(np.uint8)

        if "spacing" in data:
            spacing = np.asarray(
                data["spacing"],
                dtype=np.float64,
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
        raise ValueError(f"Image/mask shape mismatch in {path}")
    if spacing.size != 3 or np.any(spacing <= 0):
        raise ValueError(f"Invalid spacing in {path}: {spacing}")

    return image, truth, spacing


def write_csv(path, rows):
    if not rows:
        raise RuntimeError(f"No rows to write: {path}")

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("Saved:", path)


def aggregate_results(rows):
    metric_names = [
        "WT_Dice", "TC_Dice", "ET_Dice", "mean_Dice",
        "WT_IoU", "TC_IoU", "ET_IoU", "mean_IoU",
        "WT_HD95_mm", "TC_HD95_mm", "ET_HD95_mm", "mean_HD95_mm",
        "reliability_Brier", "reliability_ECE",
        "mean_reliability_ROI",
    ]

    summary = []

    for combo in COMBINATIONS:
        label = "+".join(MODALITIES[index] for index in combo)

        selected = [
            row for row in rows
            if row["modalities"] == label
        ]

        item = {
            "model": MODEL_NAME,
            "modalities": label,
            "num_modalities": len(combo),
            "patients": len(selected),
        }

        for metric in metric_names:
            values = np.asarray(
                [
                    row[metric]
                    for row in selected
                    if row[metric] is not None
                    and np.isfinite(row[metric])
                ],
                dtype=np.float64,
            )

            if values.size:
                item[metric + "_mean"] = float(values.mean())
                item[metric + "_std"] = (
                    float(values.std(ddof=1))
                    if values.size > 1
                    else 0.0
                )
                item[metric + "_valid_n"] = int(values.size)
            else:
                item[metric + "_mean"] = float("nan")
                item[metric + "_std"] = float("nan")
                item[metric + "_valid_n"] = 0

        summary.append(item)

    return summary


# ============================================================
# 8. MAIN EVALUATION
# ============================================================

def main():
    global CURRENT_SPACING

    print("=" * 75)
    print("HYBRID FULL-VOLUME VALIDATION EVALUATION")
    print("=" * 75)
    print("Split:", args.split)
    print("Device:", DEVICE)
    print("Patch size:", PATCH_SIZE)
    print("Overlap:", OVERLAP)
    print("Stride:", STRIDE)
    print("Threshold:", args.threshold)
    print("Failure Dice threshold:", args.failure_dice)
    print("Output directory:", OUT_DIR)

    model = load_hybrid_model()

    data_dir = ROOT / "data/processed" / args.split
    patient_files = sorted(data_dir.glob("*.npz"))

    if not patient_files:
        raise FileNotFoundError(
            f"No patient NPZ files found in {data_dir}"
        )

    total_scenarios = len(patient_files) * len(COMBINATIONS)

    print("\nPatients found:", len(patient_files))
    print("Modality combinations:", len(COMBINATIONS))
    print("Total patient/scenario evaluations:", total_scenarios)

    rows = []
    failure_labels = []
    failure_scores = []
    pathway_counts = {
        "joint_four_modality": 0,
        "mc_prompt_feature_completion": 0,
    }

    completed = 0

    for patient_index, patient_path in enumerate(patient_files, 1):
        patient_id = patient_path.stem

        print(
            f"\nPatient [{patient_index}/{len(patient_files)}]: "
            f"{patient_id}"
        )

        image, truth, spacing = load_patient(patient_path)
        CURRENT_SPACING = spacing

        for combo in COMBINATIONS:
            completed += 1
            modality_label = "+".join(
                MODALITIES[index] for index in combo
            )

            print(
                f"  Scenario [{completed}/{total_scenarios}]: "
                f"{modality_label}"
            )

            probabilities, reliability_map, pathway = (
                sliding_window_inference(
                    model,
                    image,
                    combo,
                )
            )

            segmentation_metrics, prediction = (
                calculate_segmentation_metrics(
                    probabilities,
                    truth,
                )
            )

            reliability_metrics = calculate_reliability_metrics(
                reliability_map,
                prediction,
                truth,
            )

            row = {
                "patient_id": patient_id,
                "model": MODEL_NAME,
                "modalities": modality_label,
                "num_modalities": len(combo),
                "pathway": pathway,
            }
            row.update(segmentation_metrics)
            row.update(reliability_metrics)
            rows.append(row)

            pathway_counts[pathway] += 1

            is_failure = (
                segmentation_metrics["mean_Dice"]
                < args.failure_dice
            )
            failure_labels.append(int(is_failure))
            failure_scores.append(
                1.0 - reliability_metrics["mean_reliability_ROI"]
            )

        # Save progress after each patient so interrupted runs retain work.
        write_csv(
            OUT_DIR / "hybrid_patient_scenario_metrics_progress.csv",
            rows,
        )

    # Patient-scenario results.
    patient_csv = OUT_DIR / "hybrid_patient_scenario_metrics.csv"
    write_csv(patient_csv, rows)

    # Summary by modality combination.
    summary = aggregate_results(rows)
    summary_csv = OUT_DIR / "hybrid_summary_by_modality.csv"
    write_csv(summary_csv, summary)

    # Failure detection summary.
    labels = np.asarray(failure_labels, dtype=int)
    scores = np.asarray(failure_scores, dtype=float)

    failure_result = {
        "model": MODEL_NAME,
        "failure_dice_threshold": args.failure_dice,
        "failure_definition": (
            f"Hybrid model mean Dice < {args.failure_dice}"
        ),
        "failure_score": (
            "1 - mean_reliability_ROI; higher values indicate "
            "lower predicted reliability"
        ),
        "number_of_scenarios": int(len(labels)),
        "number_of_failures": int(labels.sum()),
        "failure_prevalence": (
            float(labels.mean()) if len(labels) else float("nan")
        ),
        "failure_AUROC": float("nan"),
        "failure_AUPRC": float("nan"),
    }

    if len(np.unique(labels)) == 2:
        failure_result["failure_AUROC"] = float(
            roc_auc_score(labels, scores)
        )
        failure_result["failure_AUPRC"] = float(
            average_precision_score(labels, scores)
        )
        print("\nFailure detection AUROC:", failure_result["failure_AUROC"])
        print("Failure detection AUPRC:", failure_result["failure_AUPRC"])
    else:
        print(
            "\nFailure AUROC/AUPRC unavailable: "
            "only one failure class was observed."
        )

    failure_json = OUT_DIR / "hybrid_failure_detection_summary.json"
    with open(failure_json, "w", encoding="utf-8") as file:
        json.dump(
            failure_result,
            file,
            indent=4,
            allow_nan=True,
        )

    print("Saved:", failure_json)

    # Final integrity checks.
    expected_rows = len(patient_files) * len(COMBINATIONS)

    print("\n" + "=" * 75)
    print("HYBRID EVALUATION COMPLETED")
    print("=" * 75)
    print("Patients evaluated:", len(patient_files))
    print("Modality combinations:", len(COMBINATIONS))
    print("Expected rows:", expected_rows)
    print("Actual rows:", len(rows))
    print("Pathway counts:", pathway_counts)

    if len(rows) != expected_rows:
        print("WARNING: row count does not match expected count.")
    else:
        print("Row count verification: PASSED")

    print("\nOutput files:")
    print(patient_csv)
    print(summary_csv)
    print(failure_json)

    print("\nProtocol notes:")
    print("- Full-volume sliding-window inference.")
    print("- Validation split only; test set remains untouched.")
    print("- Same 15 modality combinations as the existing evaluation.")
    print("- Reliability ROI is GT WT OR predicted WT.")
    print("- ECE uses 15 bins.")
    print("- HD95 is reported in mm using saved voxel spacing.")
    print("- Hybrid full-modality and missing-modality pathways are recorded.")


if __name__ == "__main__":
    main()
