
import torch

from data.dataset import BraTSDataset


def main():

    print("Starting BraTS dataset loader test...")

    dataset = BraTSDataset(
        root_dir="data/processed",
        split="train",
        patch_size=128,
        tumor_patch_probability=0.8,
        training=True
    )

    print("\nDataset information:")
    print("Number of training patients:", len(dataset))

    # Load one actual patient sample
    sample = dataset[0]

    image = sample["image"]
    mask = sample["mask"]

    print("\nSample information:")
    print("Patient ID:", sample["patient_id"])
    print("Image shape:", tuple(image.shape))
    print("Mask shape:", tuple(mask.shape))

    print("Image dtype:", image.dtype)
    print("Mask dtype:", mask.dtype)

    print("Image minimum:", image.min().item())
    print("Image maximum:", image.max().item())

    print("WT tumor voxels:", mask[0].sum().item())
    print("TC tumor voxels:", mask[1].sum().item())
    print("ET tumor voxels:", mask[2].sum().item())

    # Verify expected dimensions
    assert image.shape == (4, 128, 128, 128)
    assert mask.shape == (3, 128, 128, 128)

    # Verify values
    assert torch.isfinite(image).all()
    assert torch.isfinite(mask).all()

    assert torch.all((mask == 0) | (mask == 1))

    # Verify tumor hierarchy
    assert torch.all(mask[2] <= mask[1])
    assert torch.all(mask[1] <= mask[0])

    print("\nAll dataset checks passed!")
    print("BraTS dataset loader TEST PASSED!")


if __name__ == "__main__":
    main()
