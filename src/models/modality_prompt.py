
import torch
import torch.nn as nn


# MRI modality order used throughout this project
MODALITIES = ["FLAIR", "T1", "T1ce", "T2"]

# Feature channels produced by the frozen 3D U-Net
FEATURE_CHANNELS = {
    "enc1": 16,
    "enc2": 32,
    "enc3": 64,
    "enc4": 128,
    "bottleneck": 256,
}


class FeaturePrompt(nn.Module):
    """
    A lightweight prompt that translates features from
    one MRI modality toward another modality's features.

    The prompt learns a residual feature correction.
    """

    def __init__(self, channels):
        super().__init__()

        self.prompt = nn.Sequential(
            nn.Conv3d(
                channels,
                channels,
                kernel_size=1,
                bias=False
            ),
            nn.GroupNorm(8, channels),
            nn.ReLU(inplace=True),

            nn.Conv3d(
                channels,
                channels,
                kernel_size=1,
                bias=True
            )
        )

    def forward(self, source_features):
        correction = self.prompt(source_features)

        # Residual feature translation
        translated_features = source_features + correction

        return translated_features


class ModalityTranslationPrompt(nn.Module):
    """
    Translates all five feature levels from one source
    modality to one target modality.
    """

    def __init__(self):
        super().__init__()

        self.prompts = nn.ModuleDict({
            name: FeaturePrompt(channels)
            for name, channels in FEATURE_CHANNELS.items()
        })

    def forward(self, source_features):

        translated_features = {}

        for name in FEATURE_CHANNELS:
            translated_features[name] = self.prompts[name](
                source_features[name]
            )

        return translated_features


class CrossModalityPromptBank(nn.Module):
    """
    Contains all 12 ordered source-to-target mappings.

    Example:
        FLAIR_to_T1
        FLAIR_to_T1ce
        ...
        T2_to_T1ce
    """

    def __init__(self):
        super().__init__()

        self.translators = nn.ModuleDict()

        for source in MODALITIES:
            for target in MODALITIES:

                if source == target:
                    continue

                key = f"{source}_to_{target}"

                self.translators[key] = (
                    ModalityTranslationPrompt()
                )

    def forward(self, source_modality, target_modality,
                source_features):

        if source_modality not in MODALITIES:
            raise ValueError(
                f"Unknown source modality: {source_modality}"
            )

        if target_modality not in MODALITIES:
            raise ValueError(
                f"Unknown target modality: {target_modality}"
            )

        if source_modality == target_modality:
            raise ValueError(
                "Source and target modalities must be different."
            )

        key = f"{source_modality}_to_{target_modality}"

        return self.translators[key](source_features)

    def number_of_mappings(self):
        return len(self.translators)


if __name__ == "__main__":

    print("=" * 60)
    print("CROSS-MODALITY PROMPT TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Create the prompt bank
    prompt_bank = CrossModalityPromptBank().to(device)

    print(
        "Number of modality mappings:",
        prompt_bank.number_of_mappings()
    )

    # Synthetic backbone feature tensors.
    # Smaller spatial dimensions are used here to test
    # the architecture without allocating a large GPU memory.
    source_features = {
        "enc1": torch.randn(1, 16, 16, 16, 16, device=device),
        "enc2": torch.randn(1, 32, 8, 8, 8, device=device),
        "enc3": torch.randn(1, 64, 4, 4, 4, device=device),
        "enc4": torch.randn(1, 128, 2, 2, 2, device=device),
        "bottleneck": torch.randn(1, 256, 1, 1, 1, device=device),
    }

    # Test one mapping
    translated = prompt_bank(
        "FLAIR",
        "T1",
        source_features
    )

    print("\nFLAIR -> T1 feature translation:")

    for name, feature in translated.items():

        print(
            f"{name:12s}: {tuple(feature.shape)}"
        )

        assert feature.shape == source_features[name].shape

    # Test all 12 mappings
    print("\nTesting all mappings...")

    for source in MODALITIES:
        for target in MODALITIES:

            if source == target:
                continue

            output = prompt_bank(
                source,
                target,
                source_features
            )

            assert set(output.keys()) == set(FEATURE_CHANNELS.keys())

    print("\nALL 12 MAPPINGS PASSED!")
    print("PROMPT ARCHITECTURE TEST PASSED!")
