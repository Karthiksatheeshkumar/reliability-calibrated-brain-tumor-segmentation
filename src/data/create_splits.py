
from pathlib import Path
import csv
import random

DATASET_DIR = Path("data/raw/MICCAI_BraTS_2018_Data_Training")
OUTPUT_DIR = Path("data/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = random.Random(SEED)

records = []

for grade in ["HGG", "LGG"]:
    grade_dir = DATASET_DIR / grade
    patients = sorted(p for p in grade_dir.iterdir() if p.is_dir())

    rng.shuffle(patients)

    n = len(patients)
    n_train = round(0.70 * n)
    n_val = round(0.15 * n)

    for i, patient in enumerate(patients):
        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"

        records.append({
            "patient_id": patient.name,
            "grade": grade,
            "split": split,
            "folder": str(patient)
        })

output_file = OUTPUT_DIR / "patient_split.csv"

with output_file.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["patient_id", "grade", "split", "folder"]
    )
    writer.writeheader()
    writer.writerows(records)

print("Patient split created successfully!")
print("Total patients:", len(records))

for split in ["train", "val", "test"]:
    selected = [r for r in records if r["split"] == split]
    hgg = sum(r["grade"] == "HGG" for r in selected)
    lgg = sum(r["grade"] == "LGG" for r in selected)

    print(f"{split.upper()}: {len(selected)} patients "
          f"(HGG={hgg}, LGG={lgg})")

print("Saved to:", output_file)
