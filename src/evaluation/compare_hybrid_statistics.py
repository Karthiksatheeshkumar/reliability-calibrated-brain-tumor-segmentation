"""
Paired statistical comparison of the hybrid model against the three
previous models using the same 43 validation patients and 15 scenarios.

Outputs are written to:
results/evaluation/hybrid_comparison/

Statistical unit:
- Each patient contributes one averaged difference per metric and group.
- Wilcoxon signed-rank tests therefore use 43 patient-level observations.
- Bootstrap confidence intervals resample patients (clusters), not rows.

This script does not load checkpoints or access the test split.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[2]

HYBRID_FILE = (
    ROOT
    / "results/evaluation/val_hybrid/"
    / "hybrid_patient_scenario_metrics.csv"
)

PREVIOUS_FILE = (
    ROOT
    / "results/evaluation/val_three_models/"
    / "patient_scenario_metrics.csv"
)

OUT_DIR = ROOT / "results/evaluation/hybrid_comparison"

HYBRID_NAME = "Hybrid_Reliability_Aware"

PREVIOUS_MODELS = [
    "Baseline_3D_UNet",
    "MC_Prompt_Without_Reliability",
    "Proposed_Reliability_Aware",
]

KEYS = ["patient_id", "modalities"]

METRICS = {
    "mean_Dice": "higher",
    "mean_IoU": "higher",
    "mean_HD95_mm": "lower",
    "reliability_Brier": "lower",
    "reliability_ECE": "lower",
}

GROUPS = [
    ("Overall", None),
    ("1_modality", 1),
    ("2_modalities", 2),
    ("3_modalities", 3),
    ("4_modalities", 4),
]

N_BOOTSTRAP = 10000
RANDOM_SEED = 42
TIE_TOLERANCE = 1e-12


def load_and_validate():
    if not HYBRID_FILE.exists():
        raise FileNotFoundError(f"Hybrid results not found: {HYBRID_FILE}")
    if not PREVIOUS_FILE.exists():
        raise FileNotFoundError(
            f"Previous-model results not found: {PREVIOUS_FILE}"
        )

    hybrid = pd.read_csv(HYBRID_FILE)
    previous = pd.read_csv(PREVIOUS_FILE)

    required_hybrid = set(KEYS + ["num_modalities", "model"] + list(METRICS))
    required_previous = set(
        KEYS + ["num_modalities", "model"] + list(METRICS)
    )

    missing_h = required_hybrid - set(hybrid.columns)
    missing_p = required_previous - set(previous.columns)

    if missing_h:
        raise ValueError(f"Hybrid CSV is missing columns: {sorted(missing_h)}")
    if missing_p:
        raise ValueError(
            f"Previous CSV is missing columns: {sorted(missing_p)}"
        )

    hybrid = hybrid[hybrid["model"] == HYBRID_NAME].copy()
    previous = previous[
        previous["model"].isin(PREVIOUS_MODELS)
    ].copy()

    if hybrid.empty:
        raise ValueError(f"No rows found for model {HYBRID_NAME}")

    if hybrid.duplicated(KEYS).any():
        duplicates = hybrid.loc[hybrid.duplicated(KEYS, keep=False), KEYS]
        raise ValueError(
            "Duplicate patient/scenario rows in hybrid CSV:\n"
            + duplicates.head(10).to_string(index=False)
        )

    for model_name in PREVIOUS_MODELS:
        model_rows = previous[previous["model"] == model_name]
        if model_rows.empty:
            raise ValueError(f"No rows found for previous model {model_name}")
        if model_rows.duplicated(KEYS).any():
            raise ValueError(
                f"Duplicate patient/scenario rows for {model_name}"
            )

    expected_hybrid = len(hybrid)
    if expected_hybrid != 645:
        warnings.warn(
            f"Expected 645 hybrid rows for the full validation protocol; "
            f"found {expected_hybrid}. Continuing with available matched rows."
        )

    return hybrid, previous


def make_matched_table(hybrid, previous, model_name):
    previous_model = previous[
        previous["model"] == model_name
    ].copy()

    hybrid_columns = KEYS + ["num_modalities"] + list(METRICS)
    previous_columns = KEYS + ["num_modalities"] + list(METRICS)

    h = hybrid[hybrid_columns].copy()
    p = previous_model[previous_columns].copy()

    merged = h.merge(
        p,
        on=KEYS,
        how="outer",
        suffixes=("_hybrid", "_previous"),
        indicator=True,
        validate="one_to_one",
    )

    unmatched = merged[merged["_merge"] != "both"]
    if not unmatched.empty:
        raise ValueError(
            f"Unmatched rows for Hybrid vs {model_name}: "
            f"{len(unmatched)}. The two evaluations must use identical "
            "patient/scenario keys."
        )

    merged = merged.drop(columns=["_merge"])

    if not np.array_equal(
        merged["num_modalities_hybrid"].to_numpy(),
        merged["num_modalities_previous"].to_numpy(),
    ):
        raise ValueError(
            f"num_modalities mismatch for Hybrid vs {model_name}"
        )

    merged["num_modalities"] = merged["num_modalities_hybrid"].astype(int)
    merged = merged.drop(
        columns=["num_modalities_hybrid", "num_modalities_previous"]
    )

    for metric in METRICS:
        merged[f"{metric}_difference"] = (
            pd.to_numeric(merged[f"{metric}_hybrid"], errors="coerce")
            - pd.to_numeric(merged[f"{metric}_previous"], errors="coerce")
        )

    return merged


def patient_level_differences(matched, metric, modality_count):
    selected = matched.copy()

    if modality_count is not None:
        selected = selected[
            selected["num_modalities"] == modality_count
        ]

    diff_col = f"{metric}_difference"
    selected[diff_col] = pd.to_numeric(
        selected[diff_col], errors="coerce"
    )
    selected = selected[np.isfinite(selected[diff_col])]

    if selected.empty:
        return selected, pd.Series(dtype=float)

    # Average a patient's scenario differences first. This prevents
    # multiple scenarios from being treated as independent patients.
    patient_diffs = (
        selected.groupby("patient_id", sort=True)[diff_col]
        .mean()
        .dropna()
    )

    return selected, patient_diffs


def bootstrap_patient_mean_ci(patient_diffs, rng):
    values = np.asarray(patient_diffs, dtype=np.float64)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return float("nan"), float("nan")

    if values.size == 1:
        value = float(values[0])
        return value, value

    indices = rng.integers(
        0, values.size, size=(N_BOOTSTRAP, values.size)
    )
    bootstrap_means = values[indices].mean(axis=1)

    lower, upper = np.percentile(bootstrap_means, [2.5, 97.5])
    return float(lower), float(upper)


def paired_wilcoxon(patient_diffs):
    values = np.asarray(patient_diffs, dtype=np.float64)
    values = values[np.isfinite(values)]

    if values.size < 2:
        return float("nan"), float("nan")

    if np.all(np.abs(values) <= TIE_TOLERANCE):
        return 0.0, 1.0

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = wilcoxon(
                values,
                zero_method="wilcox",
                alternative="two-sided",
                method="auto",
            )
        return float(result.statistic), float(result.pvalue)
    except ValueError:
        return float("nan"), float("nan")


def case_win_loss_tie_counts(selected, metric, direction):
    diff = pd.to_numeric(
        selected[f"{metric}_difference"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    diff = diff[np.isfinite(diff)]

    if direction == "higher":
        wins = int(np.sum(diff > TIE_TOLERANCE))
        losses = int(np.sum(diff < -TIE_TOLERANCE))
    else:
        # For lower-is-better metrics, a negative hybrid-minus-previous
        # difference is a hybrid win.
        wins = int(np.sum(diff < -TIE_TOLERANCE))
        losses = int(np.sum(diff > TIE_TOLERANCE))

    ties = int(diff.size - wins - losses)
    return wins, losses, ties, int(diff.size)


def run_comparison(matched, previous_model, rng):
    output_rows = []

    for group_name, modality_count in GROUPS:
        for metric, direction in METRICS.items():
            selected, patient_diffs = patient_level_differences(
                matched, metric, modality_count
            )

            # Reliability metrics are not defined for baseline or
            # unsupervised ablation models.
            if metric.startswith("reliability_") and previous_model != (
                "Proposed_Reliability_Aware"
            ):
                continue

            if selected.empty or patient_diffs.empty:
                continue

            wins, losses, ties, n_cases = case_win_loss_tie_counts(
                selected, metric, direction
            )

            patient_values = patient_diffs.to_numpy(dtype=np.float64)
            mean_difference = float(np.mean(patient_values))
            median_difference = float(np.median(patient_values))

            ci_low, ci_high = bootstrap_patient_mean_ci(
                patient_values, rng
            )
            statistic, p_value = paired_wilcoxon(patient_values)

            output_rows.append({
                "comparison": f"{HYBRID_NAME}_vs_{previous_model}",
                "group": group_name,
                "metric": metric,
                "direction_for_hybrid_win": direction,
                "matched_cases": n_cases,
                "patients": int(patient_diffs.size),
                "hybrid_wins": wins,
                "hybrid_losses": losses,
                "ties": ties,
                "mean_patient_paired_difference": mean_difference,
                "median_patient_paired_difference": median_difference,
                "bootstrap_95CI_lower": ci_low,
                "bootstrap_95CI_upper": ci_high,
                "wilcoxon_statistic_patient_level": statistic,
                "wilcoxon_p_value_patient_level": p_value,
            })

    return output_rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("HYBRID PAIRED STATISTICAL COMPARISON")
    print("=" * 76)
    print("Hybrid file:", HYBRID_FILE)
    print("Previous file:", PREVIOUS_FILE)
    print("Output directory:", OUT_DIR)

    hybrid, previous = load_and_validate()

    print("\nHybrid rows:", len(hybrid))
    for model_name in PREVIOUS_MODELS:
        count = int((previous["model"] == model_name).sum())
        print(f"{model_name}: {count} rows")

    rng = np.random.default_rng(RANDOM_SEED)

    all_summary_rows = []
    all_case_rows = []

    for model_name in PREVIOUS_MODELS:
        print(f"\nMatching Hybrid against: {model_name}")
        matched = make_matched_table(hybrid, previous, model_name)

        print("Matched patient-scenario cases:", len(matched))

        all_case_rows.append(matched)

        comparison_rows = run_comparison(
            matched, model_name, rng
        )
        all_summary_rows.extend(comparison_rows)

    if not all_summary_rows:
        raise RuntimeError("No statistical comparison results were generated.")

    summary = pd.DataFrame(all_summary_rows)
    case_differences = pd.concat(
        all_case_rows, ignore_index=True
    )

    summary_path = OUT_DIR / "hybrid_paired_statistical_summary.csv"
    cases_path = OUT_DIR / "hybrid_paired_case_differences.csv"

    summary.to_csv(summary_path, index=False)
    case_differences.to_csv(cases_path, index=False)

    metadata = {
        "validation_only": True,
        "hybrid_rows": int(len(hybrid)),
        "previous_model_rows": {
            model: int((previous["model"] == model).sum())
            for model in PREVIOUS_MODELS
        },
        "expected_cases_per_model": 645,
        "matching_keys": KEYS,
        "statistical_unit": (
            "Patient. Scenario differences are averaged within each "
            "patient before Wilcoxon testing and patient-cluster bootstrap."
        ),
        "wilcoxon_test": "Two-sided paired Wilcoxon signed-rank test",
        "bootstrap_iterations": N_BOOTSTRAP,
        "bootstrap_seed": RANDOM_SEED,
        "bootstrap_confidence_level": 0.95,
        "bootstrap_resampling_unit": "patient",
        "test_split_accessed": False,
        "notes": [
            "Positive Dice/IoU differences favor hybrid.",
            "Negative HD95/Brier/ECE differences favor hybrid.",
            "Win/loss/tie counts are scenario-level descriptive counts.",
            "P-values use patient-level averaged paired differences.",
            "Reliability comparisons are reported only against the "
            "reliability-supervised proposed model.",
            "No multiple-comparison correction is applied; interpret "
            "the many subgroup/metric tests as exploratory."
        ],
    }

    metadata_path = OUT_DIR / "comparison_protocol.json"
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 76)
    print("PAIRED STATISTICAL COMPARISON COMPLETED")
    print("=" * 76)
    print("Summary rows:", len(summary))
    print("Case-difference rows:", len(case_differences))
    print("\nOutput files:")
    print(summary_path)
    print(cases_path)
    print(metadata_path)
    print("\nInterpretation:")
    print("- Positive mean Dice/IoU difference favors hybrid.")
    print("- Negative mean HD95/Brier/ECE difference favors hybrid.")
    print("- Wilcoxon tests use 43 patient-level paired averages.")
    print("- Bootstrap confidence intervals resample patients.")
    print("- These are validation comparisons, not test-set results.")


if __name__ == "__main__":
    main()
