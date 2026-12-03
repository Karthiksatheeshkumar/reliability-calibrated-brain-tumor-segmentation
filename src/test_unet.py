
import torch
import torch.nn as nn

from models.unet3d import UNet3D


def main():

    print("Starting 3D U-Net test...")

    # Select GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))

    # Create model
    model = UNet3D(
        in_channels=4,
        out_channels=3
    ).to(device)

    print("\nModel created successfully!")

    # Create dummy MRI input
    # Batch = 1, modalities = 4, volume = 32 x 32 x 32
    x = torch.randn(
        1, 4, 32, 32, 32,
        device=device
    )

    # Forward pass
    output = model(x)

    print("\nForward pass successful!")
    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    # Create dummy target segmentation
    target = torch.rand(
        1, 3, 32, 32, 32,
        device=device
    )

    # Calculate test loss
    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(output, target)

    print("\nTest loss:", loss.item())

    # Backward pass
    loss.backward()

    print("Backward propagation successful!")

    # GPU memory information
    if device.type == "cuda":
        torch.cuda.synchronize()

        allocated = (
            torch.cuda.memory_allocated(device)
            / (1024 ** 3)
        )

        print(
            "GPU memory allocated:",
            round(allocated, 2),
            "GB"
        )

    print("\n3D U-Net TEST PASSED!")


if __name__ == "__main__":
    main()
