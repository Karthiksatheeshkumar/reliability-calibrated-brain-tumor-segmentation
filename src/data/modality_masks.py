
import random

import torch


MODALITY_NAMES = [
    "FLAIR",
    "T1",
    "T1ce",
    "T2"
]


def random_modality_dropout(
    images,
    min_missing=1,
    max_missing=3
):
    """
    Randomly remove MRI modalities from a training batch.

    Input:
        images: (B, 4, D, H, W)

    Output:
        masked_images: (B, 4, D, H, W)
        keep_mask: (B, 4)

    Each patient retains at least one MRI modality.
    """

    if images.ndim != 5:
        raise ValueError(
            f"Expected 5D image tensor, got {images.shape}"
        )

    batch_size, channels = images.shape[:2]

    if channels != 4:
        raise ValueError(
            f"Expected 4 MRI modalities, received {channels}"
        )

    if min_missing < 1 or max_missing > 3:
        raise ValueError(
            "Missing modality count must be between 1 and 3."
        )

    if min_missing > max_missing:
        raise ValueError(
            "min_missing cannot exceed max_missing."
        )

    keep_mask = torch.ones(
        (batch_size, channels),
        dtype=images.dtype,
        device=images.device
    )

    for sample_index in range(batch_size):

        missing_count = random.randint(
            min_missing,
            max_missing
        )

        missing_indices = torch.randperm(
            channels,
            device=images.device
        )[:missing_count]

        keep_mask[
            sample_index,
            missing_indices
        ] = 0.0

    # Expand mask to image dimensions.
    expanded_mask = keep_mask.view(
        batch_size,
        channels,
        1,
        1,
        1
    )

    masked_images = images * expanded_mask

    return masked_images, keep_mask


def get_single_modality_mask(modality_index):
    """
    Return a mask where only one MRI modality is available.

    Index:
        0 = FLAIR
        1 = T1
        2 = T1ce
        3 = T2
    """

    if modality_index not in range(4):
        raise ValueError(
            "Modality index must be 0, 1, 2 or 3."
        )

    mask = torch.zeros(4, dtype=torch.float32)
    mask[modality_index] = 1.0

    return mask


def get_all_single_modality_masks():
    """
    Return four deterministic single-modality masks.
    """

    return [
        get_single_modality_mask(index)
        for index in range(4)
    ]


if __name__ == "__main__":

    print("Testing random modality dropout...")

    dummy_images = torch.randn(
        2, 4, 32, 32, 32
    )

    masked_images, keep_mask = random_modality_dropout(
        dummy_images
    )

    print("Original shape:", tuple(dummy_images.shape))
    print("Masked shape:", tuple(masked_images.shape))
    print("Keep mask:")
    print(keep_mask)

    for sample_index in range(2):

        available = int(
            keep_mask[sample_index].sum().item()
        )

        missing = 4 - available

        print(
            f"Sample {sample_index + 1}: "
            f"{available} available, "
            f"{missing} missing"
        )

        assert 1 <= available <= 3

    print("\nSingle modality masks:")

    for index, mask in enumerate(
        get_all_single_modality_masks()
    ):

        print(
            f"{MODALITY_NAMES[index]}: {mask.tolist()}"
        )

    print("\nMODALITY MASK TEST PASSED!")
