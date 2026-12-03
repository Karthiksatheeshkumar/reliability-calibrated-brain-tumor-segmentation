
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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

OUTPUT = OUTPUT_DIR / "paired_modality_auroc_comparison.csv"

N_BOOTSTRAP = 5000
SEED = 42

df = pd.read_csv(INPUT)

patients = sorted(df["patient_id"].unique())
groups = [1, 2, 3, 4]

if len(patients) != 43:
    raise ValueError(f"Expected 43 patients, got {len(patients)}")

# Each patient contributes one AUROC observation per modality group.
# Scenarios within a patient remain together.

def patient_group_data(data, modality):
    result = {}

    subset = data[data["num_modalities"] == modality]

    for patient in patients:
        p = subset[subset["patient_id"] == patient]

        result[patient] = (
            p["failure"].to_numpy(dtype=int),
            1.0 - p["PRED_ONLY_mean_reliability"].to_numpy(
                dtype=float
            )
        )

    return result


group_data = {
    m: patient_group_data(df, m)
    for m in groups
}


def calculate_paired_auc_difference(sampled_patients, a, b):

    rows_a = []
    rows_b = []

    for patient in sampled_patients:
        for modality, destination in [(a, rows_a), (b, rows_b)]:

            labels, scores = group_data[modality][patient]

            destination.extend(
                zip(labels.tolist(), scores.tolist())
            )

    labels_a = np.array([x[0] for x in rows_a])
    scores_a = np.array([x[1] for x in rows_a])

    labels_b = np.array([x[0] for x in rows_b])
    scores_b = np.array([x[1] for x in rows_b])

    if len(np.unique(labels_a)) < 2:
        return np.nan

    if len(np.unique(labels_b)) < 2:
        return np.nan

    auc_a = roc_auc_score(labels_a, scores_a)
    auc_b = roc_auc_score(labels_b, scores_b)

    return auc_b - auc_a


# Observed paired differences
observed = {}

for a, b in combinations(groups, 2):

    difference = calculate_paired_auc_difference(
        patients, a, b
    )

    observed[(a, b)] = difference


# Patient-level paired bootstrap
rng = np.random.default_rng(SEED)

bootstrap_results = {
    pair: []
    for pair in observed
}

for iteration in range(N_BOOTSTRAP):

    sampled = rng.choice(
        patients,
        size=len(patients),
        replace=True
    )

    for pair in observed:

        a, b = pair

        difference = calculate_paired_auc_difference(
            sampled, a, b
        )

        if np.isfinite(difference):
            bootstrap_results[pair].append(difference)


# Two-sided empirical bootstrap tail probability.
# This is an exploratory bootstrap test, not an exact permutation test.

def bootstrap_pvalue(values, observed_difference):

    values = np.asarray(values)

    if len(values) == 0:
        return np.nan

    centered = values - np.mean(values)

    p_lower = np.mean(centered <= -abs(observed_difference))
    p_upper = np.mean(centered >= abs(observed_difference))

    return min(1.0, 2.0 * min(p_lower, p_upper))


results = []

for pair, estimate in observed.items():

    a, b = pair

    values = np.asarray(bootstrap_results[pair])

    if len(values) == 0:
        lower = upper = p_value = np.nan
    else:
        lower, upper = np.percentile(values, [2.5, 97.5])

        p_value = bootstrap_pvalue(values, estimate)

    results.append({
        "comparison": f"{a}_vs_{b}",
        "AUROC_difference_second_minus_first": estimate,
        "CI_lower": lower,
        "CI_upper": upper,
        "bootstrap_p_value": p_value,
        "valid_bootstrap_iterations": len(values),
    })


# Holm correction
valid_indices = [
    i for i, r in enumerate(results)
    if np.isfinite(r["bootstrap_p_value"])
]

ordered = sorted(
    valid_indices,
    key=lambda i: results[i]["bootstrap_p_value"]
)

m = len(ordered)
adjusted = []
running_max = 0.0

for rank, index in enumerate(ordered):

    raw = results[index]["bootstrap_p_value"]

    corrected = min(1.0, (m - rank) * raw)
    running_max = max(running_max, corrected)

    adjusted.append((index, running_max))

for index, value in adjusted:
    results[index]["Holm_adjusted_p"] = value

for i in range(len(results)):
    results[i].setdefault("Holm_adjusted_p", np.nan)


output_df = pd.DataFrame(results)
output_df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 75)
print("PAIRED MODALITY AUROC COMPARISON COMPLETED")
print("=" * 75)

print(output_df.to_string(index=False))
print("\nPatients:", len(patients))
print("Bootstrap iterations:", N_BOOTSTRAP)
print("Output:", OUTPUT)
