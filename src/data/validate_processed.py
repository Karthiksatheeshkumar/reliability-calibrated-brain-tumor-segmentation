
from pathlib import Path
import csv
import numpy as np

SPLIT_FILE = Path("data/splits/patient_split.csv")
PROCESSED_DIR = Path("data/processed")

EXPECTED_IMAGE_SHAPE = (4, 240, 240, 155)
EXPECTED_MASK_SHAPE = (3, 240, 240, 155)

total = 0
valid = 0
errors = []

split_counts = {
    "train": 0,
    "val": 0,
    "test": 0
}

with SPLIT_FILE.open("r", newline="") as file:
    patients = list(csv.DictReader(file))

print("Starting processed dataset validation...\n")

for patient in patients:
    patient_id = patient["patient_id"]
    split = patient["split"]

    total += 1
    split_counts[split] += 1

    file_path = PROCESSED_DIR / split / f"{patient_id}.npz"

    if not file_path.exists():
        errors.append(f"{patient_id}: processed file missing")
        continue

    try:
        with np.load(file_path) as data:

            required_keys = {
                "image", "mask", "affine", "spacing"
            }

            if not required_keys.issubset(data.files):
                errors.append(f"{patient_id}: missing data keys")
                continue

            image = data["image"]
            mask = data["mask"]
            affine = data["affine"]
            spacing = data["spacing"]

            patient_valid = True

            if image.shape != EXPECTED_IMAGE_SHAPE:
                errors.append(f"{patient_id}: incorrect image shape")
                patient_valid = False

            if mask.shape != EXPECTED_MASK_SHAPE:
                errors.append(f"{patient_id}: incorrect mask shape")
                patient_valid = False

            if image.dtype != np.float16:
                errors.append(f"{patient_id}: incorrect image dtype")
                patient_valid = False

            if mask.dtype != np.uint8:
                errors.append(f"{patient_id}: incorrect mask dtype")
                patient_valid = False

            if not np.isfinite(image).all():
                errors.append(f"{patient_id}: invalid image values")
                patient_valid = False

            if not np.isin(mask, [0, 1]).all():
                errors.append(f"{patient_id}: non-binary masks")
                patient_valid = False

            if not np.all(mask[2] <= mask[1]):
                errors.append(f"{patient_id}: ET is not inside TC")
                patient_valid = False

            if not np.all(mask[1] <= mask[0]):
                errors.append(f"{patient_id}: TC is not inside WT")
                patient_valid = False

            if affine.shape != (4, 4) or not np.isfinite(affine).all():
                errors.append(f"{patient_id}: invalid affine")
                patient_valid = False

            if spacing.shape != (3,) or not np.isfinite(spacing).all():
                errors.append(f"{patient_id}: invalid spacing")
                patient_valid = False

            if patient_valid:
                valid += 1

    except Exception as error:
        errors.append(f"{patient_id}: {error}")

print("\n========== VALIDATION SUMMARY ==========")
print("Total patients:", total)
print("Valid patients:", valid)
print("Failed patients:", len(errors))

print("\nSplit counts:")
for split, count in split_counts.items():
    print(f"{split.upper()}: {count}")

if errors:
    print("\nProblems found:")
    for error in errors[:30]:
        print("ERROR:", error)
else:
    print("\nAll processed files passed validation!")
