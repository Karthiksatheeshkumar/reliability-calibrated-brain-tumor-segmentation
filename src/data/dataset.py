
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class BraTSDataset(Dataset):
    """
    BraTS 2018 dataset loader.

    Each sample contains:
        image: (4, 128, 128, 128)
        mask:  (3, 128, 128, 128)

    Image channels:
        FLAIR, T1, T1ce, T2

    Mask channels:
        WT, TC, ET
    """

    def __init__(
        self,
        root_dir="data/processed",
        split="train",
        patch_size=128,
        tumor_patch_probability=0.8,
        training=True
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.patch_size = patch_size
        self.tumor_patch_probability = tumor_patch_probability
        self.training = training

        self.split_dir = self.root_dir / split

        if not self.split_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.split_dir}"
            )

        self.patient_files = sorted(
            self.split_dir.glob("*.npz")
        )

        if len(self.patient_files) == 0:
            raise RuntimeError(
                f"No .npz files found in {self.split_dir}"
            )

        print(
            f"{split.upper()} dataset loaded: "
            f"{len(self.patient_files)} patients"
        )

    def __len__(self):
        return len(self.patient_files)

    def _get_crop_start(self, volume_shape, center=None):
        """
        Calculate the starting position of a 3D crop.

        If center is supplied, the crop includes that voxel.
        Otherwise, a random crop is selected.
        """

        starts = []

        for axis, dimension in enumerate(volume_shape):

            if dimension < self.patch_size:
                raise ValueError(
                    f"Volume dimension {dimension} is smaller "
                    f"than patch size {self.patch_size}"
                )

            max_start = dimension - self.patch_size

            if center is not None:
                low = max(0, center[axis] - self.patch_size + 1)
                high = min(center[axis], max_start)

                start = np.random.randint(low, high + 1)

            elif self.training:
                start = np.random.randint(0, max_start + 1)

            else:
                start = max_start // 2

            starts.append(start)

        return starts

    def __getitem__(self, index):

        patient_file = self.patient_files[index]

        with np.load(patient_file) as data:
            image = data["image"].astype(np.float32)
            mask = data["mask"].astype(np.float32)

        if image.shape[0] != 4:
            raise ValueError(
                f"Expected 4 MRI channels, got {image.shape}"
            )

        if mask.shape[0] != 3:
            raise ValueError(
                f"Expected 3 segmentation channels, got {mask.shape}"
            )

        volume_shape = image.shape[1:]

        # Find voxels belonging to any tumor region.
        tumor_union = np.any(mask > 0, axis=0)
        tumor_indices = np.flatnonzero(tumor_union)

        center = None

        # During training, usually select a tumor-containing crop.
        if (
            self.training
            and len(tumor_indices) > 0
            and np.random.random() < self.tumor_patch_probability
        ):
            selected = np.random.choice(tumor_indices)
            center = np.unravel_index(selected, volume_shape)

        starts = self._get_crop_start(
            volume_shape,
            center=center
        )

        d, h, w = starts
        p = self.patch_size

        image = image[
            :,
            d:d+p,
            h:h+p,
            w:w+p
        ]

        mask = mask[
            :,
            d:d+p,
            h:h+p,
            w:w+p
        ]

        # Apply identical random flips to image and mask.
        if self.training:
            for axis in range(3):
                if np.random.random() < 0.5:
                    image = np.flip(image, axis=axis + 1)
                    mask = np.flip(mask, axis=axis + 1)

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        image_tensor = torch.from_numpy(image)
        mask_tensor = torch.from_numpy(mask)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "patient_id": patient_file.stem
        }
