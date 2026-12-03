
import torch
from models.unet3d import UNet3D


def main():
    print("Starting 128x128x128 U-Net GPU test...")

    device = torch.device("cuda")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model = UNet3D(
        in_channels=4,
        out_channels=3
    ).to(device)

    # Simulated four-modality MRI patch
    x = torch.randn(
        1, 4, 128, 128, 128,
        device=device
    )

    # Forward pass
    output = model(x)

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(output.shape))

    # Simulated segmentation target
    target = torch.rand_like(output)

    # Loss and backward pass
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        output, target
    )

    loss.backward()

    torch.cuda.synchronize()

    peak_memory = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    )

    print("Loss:", loss.item())
    print("Backward propagation: successful")
    print("Peak GPU memory:", round(peak_memory, 2), "GB")

    print("\n128x128x128 U-Net TEST PASSED!")


if __name__ == "__main__":
    main()
