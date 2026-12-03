
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    balanced_accuracy_score,
)

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results" / "evaluation" / "val_three_models"
    / "reliability_roi_comparison"
    / "roi_comparison_scenarios.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "evaluation" / "val_three_models"
    / "reliability_roi_comparison" / "modality_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_OUTPUT = OUTPUT_DIR / "failure_threshold_oof_predictions.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "failure_threshold_summary.csv"

df = pd.read_csv(INPUT)

required = [
    "patient_id",
    "failure",
    "PRED_ONLY_mean_reliability",
]

for column in required:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

df = df.dropna(subset=required).copy()

df["failure"] = df["failure"].astype(int)

# Higher score means greater predicted failure risk.
df["failure_score"] = (
    1.0 - df["PRED_ONLY_mean_reliability"].astype(float)
)

if not set(df["failure"].unique()).issubset({0, 1}):
    raise ValueError("Failure labels must contain only 0 and 1.")

patients = sorted(df["patient_id"].unique())

if len(patients) != 43:
    raise ValueError(f"Expected 43 patients, found {len(patients)}")


def select_youden_threshold(labels, scores):
    """Select threshold maximizing sensitivity + specificity - 1."""

    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(labels)) < 2:
        raise ValueError("Threshold selection requires both classes.")

    fpr, tpr, thresholds = roc_curve(labels, scores)

    valid = np.isfinite(thresholds)

    j_values = tpr - fpr
    j_values[~valid] = -np.inf

    best_index = int(np.argmax(j_values))

    return float(thresholds[best_index]), float(j_values[best_index])


def calculate_metrics(labels, predicted):
    tn, fp, fn, tp = confusion_matrix(
        labels, predicted, labels=[0, 1]
    ).ravel()

    return {
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Sensitivity": recall_score(
            labels, predicted, zero_division=0
        ),
        "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "Precision": precision_score(
            labels, predicted, zero_division=0
        ),
        "F1": f1_score(
            labels, predicted, zero_division=0
        ),
        "Accuracy": accuracy_score(labels, predicted),
        "Balanced_accuracy": balanced_accuracy_score(
            labels, predicted
        ),
    }


# ------------------------------------------------------------
# 1. Patient-wise leave-one-patient-out threshold evaluation
# ------------------------------------------------------------

oof_records = []

for held_out_patient in patients:

    training = df[df["patient_id"] != held_out_patient]
    testing = df[df["patient_id"] == held_out_patient]

    threshold, training_j = select_youden_threshold(
        training["failure"],
        training["failure_score"],
    )

    predictions = (
        testing["failure_score"].to_numpy() >= threshold
    ).astype(int)

    for (_, row), prediction in zip(
        testing.iterrows(), predictions
    ):
        oof_records.append({
            "patient_id": row["patient_id"],
            "failure": int(row["failure"]),
            "failure_score": float(row["failure_score"]),
            "selected_threshold": threshold,
            "predicted_failure": int(prediction),
        })


oof = pd.DataFrame(oof_records)

oof.to_csv(PREDICTIONS_OUTPUT, index=False)

oof_metrics = calculate_metrics(
    oof["failure"].to_numpy(),
    oof["predicted_failure"].to_numpy(),
)

# ------------------------------------------------------------
# 2. Select final threshold using all validation patients
# ------------------------------------------------------------

final_threshold, final_j = select_youden_threshold(
    df["failure"],
    df["failure_score"],
)

# Apparent validation performance at the final threshold.
# This is not an independent test estimate.
final_predictions = (
    df["failure_score"].to_numpy() >= final_threshold
).astype(int)

apparent_metrics = calculate_metrics(
    df["failure"].to_numpy(),
    final_predictions,
)

# ------------------------------------------------------------
# 3. Save summary
# ------------------------------------------------------------

summary = [
    {
        "evaluation": "Patient-wise_LOPO_cross_validated",
        "threshold": np.nan,
        "Youden_J": np.nan,
        **oof_metrics,
    },
    {
        "evaluation": "Full_validation_threshold_apparent",
        "threshold": final_threshold,
        "Youden_J": final_j,
        **apparent_metrics,
    },
]

summary_df = pd.DataFrame(summary)
summary_df.to_csv(SUMMARY_OUTPUT, index=False)

print("\n" + "=" * 75)
print("FAILURE DETECTION THRESHOLD EVALUATION")
print("=" * 75)

print("\nPatient-wise leave-one-patient-out performance:")
for key, value in oof_metrics.items():
    print(f"{key:22s}: {value}")

print("\nFinal threshold selected using all validation patients:")
print(f"Threshold             : {final_threshold:.6f}")
print(f"Youden J              : {final_j:.6f}")

print("\nApparent validation performance at final threshold:")
for key, value in apparent_metrics.items():
    print(f"{key:22s}: {value}")

print("\nThresholds selected across patient folds:")
print(
    oof.groupby("patient_id")["selected_threshold"]
    .first()
    .describe()
)

print("\nFiles saved:")
print(PREDICTIONS_OUTPUT)
print(SUMMARY_OUTPUT)
