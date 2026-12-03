
from pathlib import Path
import sys

import torch

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from models.unet3d import UNet3D


def main():
    print("=" * 60)
    print("STAGE 2: BACKBONE FEATURE COMPATIBILITY TEST")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    checkpoint_path = (
        Path(__file__).resolve().parents[1]
        / "checkpoints"
        / "mc_prompt"
        / "backbone"
        / "best.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    print("\nLoading checkpoint:", checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError("model_state_dict missing from checkpoint")

    model = UNet3D(in_channels=4, out_channels=3)

    result = model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    print("Checkpoint loaded successfully.")
    print("Missing keys:", result.missing_keys)
    print("Unexpected keys:", result.unexpected_keys)

    model = model.to(device)
    model.eval()

    # Freeze every backbone parameter for Stage 2.
    for parameter in model.parameters():
        parameter.requires_grad = False

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total = sum(p.numel() for p in model.parameters())

    print("\nTotal parameters:", total)
    print("Trainable backbone parameters:", trainable)

    assert trainable == 0

    # Test with a 128-cube input.
    x = torch.randn(1, 4, 128, 128, 128, device=device)

    # Test feature extraction.
    with torch.inference_mode():
        features = model.forward_features(x)

    expected_channels = {
        "enc1": 16,
        "enc2": 32,
        "enc3": 64,
        "enc4": 128,
        "bottleneck": 256
    }

    print("\nExtracted feature shapes:")

    for name, feature in features.items():
        print(f"{name:12s}: {tuple(feature.shape)}")
        assert feature.shape[1] == expected_channels[name]

    expected_shapes = {
        "enc1": (128, 128, 128),
        "enc2": (64, 64, 64),
        "enc3": (32, 32, 32),
        "enc4": (16, 16, 16),
        "bottleneck": (8, 8, 8)
    }

    for name, expected in expected_shapes.items():
        assert tuple(features[name].shape[2:]) == expected

    del features

    # Test that the original segmentation forward pass still works.
    with torch.inference_mode():
        logits = model(x)

    print("\nSegmentation output shape:", tuple(logits.shape))

    assert tuple(logits.shape) == (1, 3, 128, 128, 128)

    print("\nALL BACKBONE COMPATIBILITY TESTS PASSED!")


if __name__ == "__main__":
    main()
