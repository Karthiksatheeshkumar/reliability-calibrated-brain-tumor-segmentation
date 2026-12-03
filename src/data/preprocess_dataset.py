
from pathlib import Path
import csv
import nibabel as nib
import numpy as np

DATASET_DIR = Path(
    "data/raw/MICCAI_BraTS_2018_Data_Training"
)

SPLIT_FILE = Path("data/splits/patient_split.csv")
OUTPUT_DIR = Path("data/processed")

MODALITIES = ["flair", "t1", "t1ce", "t2"]

def normalize_mri(image):
    image = image.astype(np.float32)

    brain_mask = image != 0

    if not np.any(brain_mask):
        raise ValueError("No non-zero voxels found.")

    mean = image[brain_mask].mean()
    std = image[brain_mask].std()

    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("Invalid normalization statistics.")

    if std < 1e-8:
        raise ValueError("Almost zero intensity variation.")

    normalized = np.zeros_like(image, dtype=np.float32)
    normalized[brain_mask] = (
        image[brain_mask] - mean
    ) / std

    if not np.isfinite(normalized).all():
        raise ValueError("NaN or Inf after normalization.")

    return normalized


def preprocess_patient(patient_id, grade, split):
    patient_dir = DATASET_DIR / grade / patient_id

    images = []
    reference_affine = None
    reference_shape = None

    for modality in MODALITIES:
        path = patient_dir / f"{patient_id}_{modality}.nii"
        nii = nib.load(str(path))

        if reference_affine is None:
            reference_affine = nii.affine.copy()
            reference_shape = nii.shape
        else:
            if nii.shape != reference_shape:
                raise ValueError("Image shape mismatch.")

            if not np.allclose(
                nii.affine, reference_affine, atol=1e-4
            ):
                raise ValueError("Image affine mismatch.")

        data = nii.get_fdata(dtype=np.float32)
        images.append(normalize_mri(data))

    # Four MRI channels
    input_volume = np.stack(images, axis=0)

    # Load segmentation
    seg_path = patient_dir / f"{patient_id}_seg.nii"
    seg_nii = nib.load(str(seg_path))

    if seg_nii.shape != reference_shape:
        raise ValueError("Segmentation shape mismatch.")

    if not np.allclose(
        seg_nii.affine, reference_affine, atol=1e-4
    ):
        raise ValueError("Segmentation affine mismatch.")

    segmentation = seg_nii.get_fdata(dtype=np.float32)

    valid_labels = np.isin(segmentation, [0, 1, 2, 4])
    if not np.all(valid_labels):
        raise ValueError("Unexpected segmentation labels.")

    # BraTS tumor regions
    wt = np.isin(segmentation, [1, 2, 4])
    tc = np.isin(segmentation, [1, 4])
    et = segmentation == 4

    target_masks = np.stack(
        [wt, tc, et], axis=0
    ).astype(np.uint8)

    # Validate tumor-region hierarchy
    if not np.all(et <= tc) or not np.all(tc <= wt):
        raise ValueError("Tumor mask hierarchy failed.")

    # Save patient
    output_folder = OUTPUT_DIR / split
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / f"{patient_id}.npz"

    np.savez_compressed(
        output_path,
        image=input_volume.astype(np.float16),
        mask=target_masks,
        affine=reference_affine,
        spacing=np.asarray(
            nib.load(str(patient_dir / f"{patient_id}_flair.nii")
            ).header.get_zooms()[:3],
            dtype=np.float32
        )
    )

    return output_path


def main():
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(SPLIT_FILE)

    with SPLIT_FILE.open("r", newline="") as file:
        patients = list(csv.DictReader(file))

    print("Starting full BraTS preprocessing...")
    print("Patients to process:", len(patients))

    successful = 0
    failed = []

    for index, patient in enumerate(patients, start=1):
        patient_id = patient["patient_id"]
        grade = patient["grade"]
        split = patient["split"]

        try:
            preprocess_patient(patient_id, grade, split)
            successful += 1

        except Exception as error:
            failed.append((patient_id, str(error)))

        if index % 25 == 0 or index == len(patients):
            print(
                f"Progress: {index}/{len(patients)} "
                f"| Successful: {successful} "
                f"| Failed: {len(failed)}"
            )

    print("\n========== PREPROCESSING SUMMARY ==========")
    print("Total patients:", len(patients))
    print("Successful:", successful)
    print("Failed:", len(failed))

    if failed:
        print("\nPatients requiring attention:")
        for patient_id, error in failed:
            print(patient_id, ":", error)
    else:
        print("\nAll patients preprocessed successfully!")


if __name__ == "__main__":
    main()
