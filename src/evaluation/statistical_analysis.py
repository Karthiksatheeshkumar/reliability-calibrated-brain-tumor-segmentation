
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "results" / "evaluation" / "val_three_models"
    / "patient_scenario_metrics.csv"
)

OUTPUT_PATH = (
    ROOT / "results" / "evaluation" / "val_three_models"
    / "patient_level_statistical_results.csv"
)

# --------------------------------------------------
# LOAD AND MATCH RESULTS
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

pivot = df.pivot(
    index=["patient_id", "modalities"],
    columns="model",
    values="mean_Dice"
)

required_models = [
    "Baseline_3D_UNet",
    "MC_Prompt_Without_Reliability",
    "Proposed_Reliability_Aware"
]

if pivot[required_models].isna().any().any():
    raise ValueError("Missing model results in matched scenarios.")

# Calculate paired differences for every modality scenario.
scenario_differences = pd.DataFrame(index=pivot.index)

scenario_differences["Ablation_vs_Baseline"] = (
    pivot["MC_Prompt_Without_Reliability"]
    - pivot["Baseline_3D_UNet"]
)

scenario_differences["Proposed_vs_Baseline"] = (
    pivot["Proposed_Reliability_Aware"]
    - pivot["Baseline_3D_UNet"]
)

scenario_differences["Proposed_vs_Ablation"] = (
    pivot["Proposed_Reliability_Aware"]
    - pivot["MC_Prompt_Without_Reliability"]
)

# Average the 15 scenarios within each patient.
patient_results = scenario_differences.groupby(
    level="patient_id"
).mean()

if len(patient_results) != 43:
    raise ValueError(
        f"Expected 43 patients, found {len(patient_results)}."
    )

patient_results.to_csv(OUTPUT_PATH)

# --------------------------------------------------
# STATISTICAL TESTS AND PATIENT BOOTSTRAP
# --------------------------------------------------

rng = np.random.default_rng(42)
BOOTSTRAP_ITERATIONS = 10000

comparisons = [
    "Ablation_vs_Baseline",
    "Proposed_vs_Baseline",
    "Proposed_vs_Ablation"
]

results = []

for name in comparisons:

    differences = patient_results[name].to_numpy()
    n = len(differences)

    # Wilcoxon signed-rank test
    wilcoxon_result = wilcoxon(
        differences,
        alternative="two-sided"
    )

    # Paired t-test against zero difference
    ttest_result = ttest_rel(
        differences,
        np.zeros(n)
    )

    # Patient-level bootstrap confidence interval
    bootstrap_means = np.empty(BOOTSTRAP_ITERATIONS)

    for i in range(BOOTSTRAP_ITERATIONS):
        sample = rng.choice(
            differences,
            size=n,
            replace=True
        )
        bootstrap_means[i] = sample.mean()

    ci_lower, ci_upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    results.append({
        "Comparison": name,
        "Patients": n,
        "Mean_Difference": differences.mean(),
        "Positive_Patients": int((differences > 1e-6).sum()),
        "Negative_Patients": int((differences < -1e-6).sum()),
        "Tied_Patients": int((np.abs(differences) <= 1e-6).sum()),
        "Wilcoxon_p": wilcoxon_result.pvalue,
        "Paired_t_test_p": ttest_result.pvalue,
        "Bootstrap_CI_Lower": ci_lower,
        "Bootstrap_CI_Upper": ci_upper
    })

results_df = pd.DataFrame(results)

# --------------------------------------------------
# HOLM MULTIPLE-COMPARISON CORRECTION
# --------------------------------------------------

p_values = results_df["Wilcoxon_p"].to_numpy()
order = np.argsort(p_values)

adjusted = np.empty(len(p_values))
running_max = 0.0
m = len(p_values)

for rank, index in enumerate(order):
    adjusted_value = (m - rank) * p_values[index]
    running_max = max(running_max, adjusted_value)
    adjusted[index] = min(running_max, 1.0)

results_df["Wilcoxon_Holm_adjusted_p"] = adjusted

# --------------------------------------------------
# DISPLAY
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)

print("\nPATIENT-LEVEL STATISTICAL ANALYSIS")
print("Patients:", len(patient_results))
print("Bootstrap iterations:", BOOTSTRAP_ITERATIONS)

display_columns = [
    "Comparison",
    "Patients",
    "Mean_Difference",
    "Positive_Patients",
    "Negative_Patients",
    "Tied_Patients",
    "Wilcoxon_p",
    "Wilcoxon_Holm_adjusted_p",
    "Paired_t_test_p",
    "Bootstrap_CI_Lower",
    "Bootstrap_CI_Upper"
]

print(
    results_df[display_columns].round(6).to_string(index=False)
)

results_df.to_csv(
    ROOT / "results" / "evaluation" / "val_three_models"
    / "statistical_test_summary.csv",
    index=False
)

print("\nSaved patient-level results:", OUTPUT_PATH)
print(
    "Saved statistical summary:",
    ROOT / "results" / "evaluation" / "val_three_models"
    / "statistical_test_summary.csv"
)
