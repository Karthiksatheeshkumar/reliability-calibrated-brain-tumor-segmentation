
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, average_precision_score

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "results" / "evaluation" / "val_three_models"
    / "reliability_roi_comparison"
    / "roi_comparison_scenarios.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "evaluation" / "val_three_models"
    / "reliability_roi_comparison"
    / "modality_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "patient_bootstrap_confidence_intervals.csv"

# ============================================================
# SETTINGS
# ============================================================

N_BOOTSTRAP = 2000
SEED = 42

rng = np.random.default_rng(SEED)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

required = [
    "patient_id",
    "num_modalities",
    "failure",
    "PRED_ONLY_Brier",
    "PRED_ONLY_ECE",
    "PRED_ONLY_mean_reliability",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

patients = df["patient_id"].unique()

if len(patients) != 43:
    raise ValueError(
        f"Expected 43 patients, found {len(patients)}"
    )

# Keep every scenario belonging to each patient together.
patient_data = {
    patient: df[df["patient_id"] == patient].copy()
    for patient in patients
}

# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(data):

    failures = data["failure"].to_numpy(dtype=int)

    reliability = data[
        "PRED_ONLY_mean_reliability"
    ].to_numpy(dtype=float)

    failure_score = 1.0 - reliability

    brier = data["PRED_ONLY_Brier"].mean()
    ece = data["PRED_ONLY_ECE"].mean()
    mean_reliability = np.mean(reliability)
    prevalence = np.mean(failures)

    if len(np.unique(failures)) == 2:
        auroc = roc_auc_score(failures, failure_score)
        auprc = average_precision_score(failures, failure_score)
    else:
        auroc = np.nan
        auprc = np.nan

    return {
        "Brier": brier,
        "ECE": ece,
        "mean_reliability": mean_reliability,
        "failure_prevalence": prevalence,
        "AUROC": auroc,
        "AUPRC": auprc,
    }


# ============================================================
# PATIENT-LEVEL BOOTSTRAP
# ============================================================

all_results = []

for modality_count in [1, 2, 3, 4]:

    original = df[
        df["num_modalities"] == modality_count
    ].copy()

    point = calculate_metrics(original)

    bootstrap_values = {
        metric: []
        for metric in point
    }

    valid_auc = 0
    valid_auprc = 0

    for iteration in range(N_BOOTSTRAP):

        sampled_patients = rng.choice(
            patients,
            size=len(patients),
            replace=True
        )

        sampled_frames = [
            patient_data[p]
            for p in sampled_patients
        ]

        bootstrap_df = pd.concat(
            sampled_frames,
            ignore_index=True
        )

        group = bootstrap_df[
            bootstrap_df["num_modalities"] == modality_count
        ]

        if group.empty:
            continue

        metrics = calculate_metrics(group)

        for metric, value in metrics.items():
            if np.isfinite(value):
                bootstrap_values[metric].append(value)

        if np.isfinite(metrics["AUROC"]):
            valid_auc += 1

        if np.isfinite(metrics["AUPRC"]):
            valid_auprc += 1

    # ========================================================
    # CONFIDENCE INTERVALS
    # ========================================================

    result = {
        "num_modalities": modality_count,
        "patients": len(patients),
        "scenarios": len(original),
        "bootstrap_iterations": N_BOOTSTRAP,
        "valid_AUROC_bootstraps": valid_auc,
        "valid_AUPRC_bootstraps": valid_auprc,
    }

    for metric, point_value in point.items():

        values = np.asarray(bootstrap_values[metric])

        result[f"{metric}_estimate"] = point_value

        if len(values) > 0:
            result[f"{metric}_CI_lower"] = np.percentile(
                values, 2.5
            )
            result[f"{metric}_CI_upper"] = np.percentile(
                values, 97.5
            )
        else:
            result[f"{metric}_CI_lower"] = np.nan
            result[f"{metric}_CI_upper"] = np.nan

    all_results.append(result)

# ============================================================
# SAVE
# ============================================================

summary = pd.DataFrame(all_results)

summary.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 75)
print("PATIENT-LEVEL RELIABILITY BOOTSTRAP COMPLETED")
print("=" * 75)

print(summary.to_string(index=False))

print("\nOutput:")
print(OUTPUT_FILE)

print("\nBootstrap iterations:", N_BOOTSTRAP)
print("Patient sampling unit: 43 validation patients")
print("Random seed:", SEED)
