
from pathlib import Path
import nibabel as nib
import numpy as np

DATASET_DIR = Path(
    "data/raw/MICCAI_BraTS_2018_Data_Training"
)

MODALITIES = ["flair", "t1", "t1ce", "t2", "seg"]

total_patients = 0
valid_patients = 0
failed_patients = []

print("Starting BraTS 2018 dataset verification...\n")

for grade in ["HGG", "LGG"]:
    grade_dir = DATASET_DIR / grade

    if not grade_dir.exists():
        print(f"ERROR: Missing folder: {grade_dir}")
        continue

    patients = sorted(
        p for p in grade_dir.iterdir() if p.is_dir()
    )

    print(f"{grade}: {len(patients)} patients")

    for patient in patients:
        total_patients += 1
        patient_valid = True
        shapes = {}

        for modality in MODALITIES:
            file_path = (
                patient / f"{patient.name}_{modality}.nii"
            )

            if not file_path.exists():
                print(f"MISSING: {file_path}")
                patient_valid = False
                continue

            try:
                image = nib.load(str(file_path))
                shapes[modality] = image.shape

            except Exception as error:
                print(f"UNREADABLE: {file_path}")
                print(error)
                patient_valid = False

        if len(shapes) == 5:
            if len(set(shapes.values())) != 1:
                print(f"SHAPE MISMATCH: {patient.name}")
                print(shapes)
                patient_valid = False

        if patient_valid:
            valid_patients += 1
        else:
            failed_patients.append(patient.name)

print("\n========== VERIFICATION SUMMARY ==========")
print("Total patients:", total_patients)
print("Valid patients:", valid_patients)
print("Failed patients:", len(failed_patients))

if failed_patients:
    print("\nPatients requiring attention:")
    for patient in failed_patients:
        print(patient)
else:
    print("\nAll patient files passed the initial checks!")

# Inspect one sample segmentation
sample_patient = (
    DATASET_DIR / "HGG" / "Brats18_2013_10_1"
)

seg_path = sample_patient / (
    "Brats18_2013_10_1_seg.nii"
)

if seg_path.exists():
    segmentation = nib.load(str(seg_path))
    seg_data = np.asanyarray(segmentation.dataobj)

    print("\nSample segmentation information:")
    print("Image dimensions:", segmentation.shape)
    print("Unique segmentation labels:",
          np.unique(seg_data))
