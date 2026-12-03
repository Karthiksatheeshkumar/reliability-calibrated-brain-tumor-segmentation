
import torch
import torch.nn.functional as F


def make_starts(length, patch_size, stride):
    """Generate patch start positions and ensure the final edge is covered."""
    if length <= patch_size:
        return [0]

    starts = list(range(0, length - patch_size + 1, stride))
    final_start = length - patch_size

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def make_gaussian_weight(patch_size):
    """
    Give the centre of each patch more weight than its edges.
    This reduces visible seams when overlapping predictions are combined.
    """
    coords = torch.arange(patch_size, dtype=torch.float32)
    center = (patch_size - 1) / 2.0
    sigma = patch_size / 8.0

    one_d = torch.exp(-0.5 * ((coords - center) / sigma) ** 2)

    weight = (
        one_d[:, None, None]
        * one_d[None, :, None]
        * one_d[None, None, :]
    )

    weight = weight / weight.max()
    weight = weight.clamp_min(0.01)

    return weight.unsqueeze(0).unsqueeze(0)


@torch.inference_mode()
def sliding_window_predict(
    model,
    image,
    device,
    patch_size=128,
    overlap=0.5,
    use_amp=True
):
    """
    Predict the complete 3D volume using overlapping patches.

    Args:
        model: trained 3D U-Net
        image: CPU tensor with shape (1, 4, D, H, W)
        device: torch device
        patch_size: patch width, height and depth
        overlap: fraction of overlap between patches
        use_amp: use mixed precision on CUDA

    Returns:
        CPU probability tensor with shape (3, D, H, W)
    """

    if image.ndim != 5 or image.shape[0] != 1:
        raise ValueError(
            "Expected image shape (1, 4, D, H, W), "
            f"received {tuple(image.shape)}"
        )

    if image.shape[1] != 4:
        raise ValueError("Expected four MRI modalities.")

    if not 0 <= overlap < 1:
        raise ValueError("overlap must be between 0 and 1.")

    model.eval()

    original_d, original_h, original_w = image.shape[2:]

    pad_d = max(0, patch_size - original_d)
    pad_h = max(0, patch_size - original_h)
    pad_w = max(0, patch_size - original_w)

    # Pad only at the end of each axis when necessary.
    if pad_d or pad_h or pad_w:
        image = F.pad(
            image,
            (0, pad_w, 0, pad_h, 0, pad_d)
        )

    _, _, depth, height, width = image.shape

    stride = max(1, int(patch_size * (1.0 - overlap)))

    d_starts = make_starts(depth, patch_size, stride)
    h_starts = make_starts(height, patch_size, stride)
    w_starts = make_starts(width, patch_size, stride)

    # Accumulate predictions on CPU to conserve GPU memory.
    probability_sum = torch.zeros(
        (1, 3, depth, height, width),
        dtype=torch.float32,
        device="cpu"
    )

    weight_sum = torch.zeros(
        (1, 1, depth, height, width),
        dtype=torch.float32,
        device="cpu"
    )

    importance = make_gaussian_weight(patch_size)

    for d in d_starts:
        for h in h_starts:
            for w in w_starts:

                patch = image[
                    :,
                    :,
                    d:d + patch_size,
                    h:h + patch_size,
                    w:w + patch_size
                ].to(device, non_blocking=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=(use_amp and device.type == "cuda")
                ):
                    logits = model(patch)

                probabilities = torch.sigmoid(
                    logits.float()
                ).cpu()

                probability_sum[
                    :,
                    :,
                    d:d + patch_size,
                    h:h + patch_size,
                    w:w + patch_size
                ] += probabilities * importance

                weight_sum[
                    :,
                    :,
                    d:d + patch_size,
                    h:h + patch_size,
                    w:w + patch_size
                ] += importance

    final_probabilities = (
        probability_sum / weight_sum.clamp_min(1e-8)
    )

    # Remove padding and return (3, D, H, W).
    final_probabilities = final_probabilities[
        0,
        :,
        :original_d,
        :original_h,
        :original_w
    ]

    return final_probabilities
