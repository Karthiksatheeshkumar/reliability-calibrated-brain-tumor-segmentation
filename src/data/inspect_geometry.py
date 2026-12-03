from pathlib import Path
import nibabel as nib
import numpy as np

DATASET_DIR = Path(
    "data/raw/MICCAI_BraTS_2018_Data_Training"
)

MODALITIES = ["flair", "t1", "t1ce", "t2", "seg"]

total = 0
geometry_errors = []

print("Checking MRI geometry for all patients...\n")

for grade in ["HGG", "LGG"]:
    grade_dir = DATASET_DIR / grade

    for patient in sorted(grade_dir.iterdir()):
        if not patient.is_dir():
            continue

        total += 1
        reference_affine = None
        reference_shape = None

        for modality in MODALITIES:
            path = patient / f"{patient.name}_{modality}.nii"
            image = nib.load(str(path))

            if reference_affine is None:
                reference_affine = image.affine
                reference_shape = image.shape
            else:
                if image.shape != reference_shape:
                    geometry_errors.append(
                        f"{patient.name}: shape mismatch"
                    )

                if not np.allclose(
                    image.affine, reference_affine, atol=1e-4
                ):
                    geometry_errors.append(
                        f"{patient.name}: affine mismatch ({modality})"
                    )

print("Patients checked:", total)
print("Geometry issues:", len(geometry_errors))

for error in geometry_errors[:20]:
    print("ERROR:", error)

# Inspect voxel values in one patient
sample = DATASET_DIR / "HGG" / "Brats18_2013_10_1"

print("\nSample voxel-value inspection:")

for modality in MODALITIES:
    path = sample / f"{sample.name}_{modality}.nii"
    image = nib.load(str(path))
    data = image.get_fdata(dtype=np.float32)

    print(f"\n{modality.upper()}")
    print("Shape:", data.shape)
    print("Voxel spacing:", image.header.get_zooms()[:3])
    print("Orientation:", nib.aff2axcodes(image.affine))
    print("Minimum:", np.min(data))
    print("Maximum:", np.max(data))
    print("Contains NaN:", np.isnan(data).any())
    print("Contains Inf:", np.isinf(data).any())

    if modality == "seg":
        print("Labels:", np.unique(data))