
from pathlib import Path
import nibabel as nib
import numpy as np

# Dataset location
DATASET_DIR = Path(
    "data/raw/MICCAI_BraTS_2018_Data_Training"
)

OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATIENT_ID = "Brats18_2013_10_1"
PATIENT_DIR = DATASET_DIR / "HGG" / PATIENT_ID

# Keep this order consistent throughout the project
MODALITIES = ["flair", "t1", "t1ce", "t2"]


def normalize_mri(image):
    """Z-score normalize non-zero MRI voxels."""

    image = image.astype(np.float32)

    brain_mask = image != 0

    if not np.any(brain_mask):
        raise ValueError("MRI volume contains no non-zero voxels.")

    mean = image[brain_mask].mean()
    std = image[brain_mask].std()

    if std < 1e-8:
        raise ValueError("MRI volume has almost zero intensity variation.")

    normalized = np.zeros_like(image, dtype=np.float32)
    normalized[brain_mask] = (
        image[brain_mask] - mean
    ) / std

    return normalized


print("Starting sample preprocessing...\n")

# Load and normalize the four MRI modalities
normalized_modalities = []

for modality in MODALITIES:
    file_path = PATIENT_DIR / f"{PATIENT_ID}_{modality}.nii"

    image = nib.load(str(file_path)).get_fdata(
        dtype=np.float32
    )

    normalized = normalize_mri(image)
    normalized_modalities.append(normalized)

    print(
        f"{modality.upper()}: "
        f"shape={normalized.shape}, "
        f"mean={normalized[normalized != 0].mean():.4f}, "
        f"std={normalized[normalized != 0].std():.4f}"
    )

# Shape: (4, 240, 240, 155)
input_volume = np.stack(normalized_modalities, axis=0)

# Load original segmentation
seg_path = PATIENT_DIR / f"{PATIENT_ID}_seg.nii"

segmentation = nib.load(str(seg_path)).get_fdata(
    dtype=np.float32
)

# Create three overlapping tumor-region masks
wt = np.isin(segmentation, [1, 2, 4])
tc = np.isin(segmentation, [1, 4])
et = segmentation == 4

# Shape: (3, 240, 240, 155)
target_masks = np.stack(
    [wt, tc, et],
    axis=0
).astype(np.uint8)

# Save using float16 for MRI data to reduce storage
output_file = OUTPUT_DIR / f"{PATIENT_ID}_processed.npz"

np.savez_compressed(
    output_file,
    image=input_volume.astype(np.float16),
    mask=target_masks
)

print("\nPreprocessing completed!")
print("Input shape:", input_volume.shape)
print("Target shape:", target_masks.shape)
print("Saved file:", output_file)

print("\nTumor voxel counts:")
print("WT:", int(wt.sum()))
print("TC:", int(tc.sum()))
print("ET:", int(et.sum()))

# Verify the saved file
saved = np.load(output_file)

print("\nSaved data verification:")
print("Image shape:", saved["image"].shape)
print("Mask shape:", saved["mask"].shape)
print("Image dtype:", saved["image"].dtype)
print("Mask dtype:", saved["mask"].dtype)

# Check that the tumor regions are nested correctly
assert np.all(et <= tc)
assert np.all(tc <= wt)

print("Tumor mask hierarchy: VALID")
