
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.metrics import roc_auc_score, average_precision_score

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT
    / "results"
    / "evaluation"
    / "val_three_models"
    / "reliability_roi_comparison"
    / "roi_comparison_scenarios.csv"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "evaluation"
    / "val_three_models"
    / "reliability_roi_comparison"
    / "modality_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOAD VALIDATION RESULTS
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "patient_id",
    "num_modalities",
    "failure",
    "PRED_ONLY_Brier",
    "PRED_ONLY_ECE",
    "PRED_ONLY_mean_reliability",
    "PRED_ONLY_empty_roi",
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if len(df) != 645:
    raise ValueError(
        f"Expected 645 scenarios, found {len(df)}"
    )

# ============================================================
# ANALYZE EACH MODALITY GROUP
# ============================================================

results = []

for modality_count in [1, 2, 3, 4]:

    group = df[
        df["num_modalities"] == modality_count
    ].copy()

    if group.empty:
        continue

    failures = group["failure"].astype(int).to_numpy()

    failure_scores = (
        1.0 - group["PRED_ONLY_mean_reliability"].to_numpy()
    )

    valid_auc = (
        np.isfinite(failure_scores)
        & np.isfinite(failures)
    )

    valid_brier = group["PRED_ONLY_Brier"].dropna()
    valid_ece = group["PRED_ONLY_ECE"].dropna()
    valid_reliability = (
        group["PRED_ONLY_mean_reliability"].dropna()
    )

    # AUROC and AUPRC require both classes
    if len(np.unique(failures[valid_auc])) == 2:

        auroc = roc_auc_score(
            failures[valid_auc],
            failure_scores[valid_auc]
        )

        auprc = average_precision_score(
            failures[valid_auc],
            failure_scores[valid_auc]
        )

    else:
        auroc = np.nan
        auprc = np.nan

    results.append({
        "num_modalities": modality_count,
        "total_scenarios": len(group),
        "unique_patients": group["patient_id"].nunique(),

        "failure_count": int(failures.sum()),
        "failure_prevalence": float(failures.mean()),

        "Brier_mean": (
            float(valid_brier.mean())
            if len(valid_brier) else np.nan
        ),

        "ECE_mean": (
            float(valid_ece.mean())
            if len(valid_ece) else np.nan
        ),

        "mean_reliability": (
            float(valid_reliability.mean())
            if len(valid_reliability) else np.nan
        ),

        "failure_AUROC": auroc,
        "failure_AUPRC": auprc,

        "empty_ROI_count": int(
            group["PRED_ONLY_empty_roi"].astype(bool).sum()
        ),

        "valid_failure_scores": int(valid_auc.sum()),
    })

# ============================================================
# SAVE RESULTS
# ============================================================

summary = pd.DataFrame(results)

output_file = OUTPUT_DIR / "reliability_by_modality.csv"

summary.to_csv(output_file, index=False)

print("\n" + "=" * 75)
print("RELIABILITY ANALYSIS BY MODALITY COMPLETED")
print("=" * 75)

print(summary.to_string(index=False))

print("\nOutput file:")
print(output_file)

print("\nTotal scenarios analyzed:", len(df))
print("Unique validation patients:", df["patient_id"].nunique())
