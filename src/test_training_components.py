
import torch
from torch.utils.data import DataLoader

from data.dataset import BraTSDataset
from models.unet3d import UNet3D
from training.losses import DiceBCELoss


def main():

    print("Starting integrated training component test...")

    device = torch.device("cuda")

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(device))

    # 1. Load actual BraTS training data
    dataset = BraTSDataset(
        root_dir="data/processed",
        split="train",
        patch_size=128,
        tumor_patch_probability=0.8,
        training=True
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    # 2. Load one batch
    batch = next(iter(loader))

    images = batch["image"].to(device)
    masks = batch["mask"].to(device)

    print("\nActual BraTS batch:")
    print("Image shape:", tuple(images.shape))
    print("Mask shape:", tuple(masks.shape))

    # 3. Create model
    model = UNet3D(
        in_channels=4,
        out_channels=3
    ).to(device)

    model.train()

    # 4. Create loss function
    criterion = DiceBCELoss()

    # 5. Create optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=2e-4
    )

    # 6. Forward pass
    optimizer.zero_grad(set_to_none=True)

    predictions = model(images)

    print("\nPrediction shape:", tuple(predictions.shape))

    # 7. Calculate loss
    total_loss, dice_loss, bce_loss = criterion(
        predictions,
        masks
    )

    print("\nLoss information:")
    print("Total loss:", total_loss.item())
    print("Dice loss:", dice_loss.item())
    print("BCE loss:", bce_loss.item())

    # 8. Backward propagation
    total_loss.backward()

    # 9. Optimizer update
    optimizer.step()

    torch.cuda.synchronize()

    print("\nBackward propagation: successful")
    print("Optimizer update: successful")

    peak_memory = (
        torch.cuda.max_memory_allocated(device)
        / (1024 ** 3)
    )

    print(
        "Peak GPU memory:",
        round(peak_memory, 2),
        "GB"
    )

    print("\nINTEGRATED TRAINING COMPONENT TEST PASSED!")


if __name__ == "__main__":
    main()
