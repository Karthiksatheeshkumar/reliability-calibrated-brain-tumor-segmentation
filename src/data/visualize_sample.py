
from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

DATASET_DIR = Path(
    "data/raw/MICCAI_BraTS_2018_Data_Training"
)

patient = DATASET_DIR / "HGG" / "Brats18_2013_10_1"

modalities = ["flair", "t1", "t1ce", "t2", "seg"]

images = {}

for modality in modalities:
    path = patient / f"{patient.name}_{modality}.nii"
    images[modality] = nib.load(str(path)).get_fdata()

# Choose the middle axial slice
slice_index = images["flair"].shape[2] // 2

fig, axes = plt.subplots(1, 5, figsize=(18, 4))

for ax, modality in zip(axes, modalities):
    ax.imshow(
        images[modality][:, :, slice_index].T,
        cmap="gray" if modality != "seg" else "viridis",
        origin="lower"
    )
    ax.set_title(modality.upper())
    ax.axis("off")

plt.tight_layout()
plt.show()
