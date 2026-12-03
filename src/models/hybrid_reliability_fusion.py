
from pathlib import Path
import sys

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.modality_prompt import (
    MODALITIES,
    FEATURE_CHANNELS,
)
from src.models.reliability_fusion import (
    FeatureGate,
)

FEATURE_NAMES = (
    "enc1",
    "enc2",
    "enc3",
    "enc4",
    "bottleneck",
)


class HybridReliabilityAwareSegmenter(nn.Module):
    """
    Hybrid reliability-aware brain tumour segmentation.

    Four modalities:
        Joint four-channel U-Net encoder.

    Missing modalities:
        Independent modality encoding,
        MC-Prompt feature translation,
        learned feature gating.

    Both pathways:
        Shared trainable decoder and reliability head.

    Assumption:
        All samples in a batch must have the same modality mask.
        The current training configuration uses batch_size=1.
    """

    def __init__(self, backbone, prompt_bank):

        super().__init__()

        self.backbone = backbone
        self.prompt_bank = prompt_bank

        # Freeze the pretrained encoder and prompt bank.
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        for parameter in self.prompt_bank.parameters():
            parameter.requires_grad = False

        # Trainable feature gates for missing-modality pathway.
        self.gates = nn.ModuleDict({
            name: FeatureGate(FEATURE_CHANNELS[name])
            for name in FEATURE_NAMES
        })

        # Unfreeze the shared U-Net decoder.
        decoder_modules = (
            "up4",
            "dec4",
            "up3",
            "dec3",
            "up2",
            "dec2",
            "up1",
            "dec1",
            "final_conv",
        )

        for module_name in decoder_modules:
            module = getattr(self.backbone, module_name)

            for parameter in module.parameters():
                parameter.requires_grad = True

        # Trainable voxel-level reliability head.
        self.reliability_head = nn.Sequential(
            nn.Conv3d(
                16,
                8,
                kernel_size=3,
                padding=1,
            ),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=True),
            nn.Conv3d(
                8,
                1,
                kernel_size=1,
            ),
        )

    def train(self, mode=True):

        super().train(mode)

        # Keep pretrained encoder and prompts in evaluation mode.
        self.backbone.eval()
        self.prompt_bank.eval()

        return self

    def _decode(self, features):

        x = self.backbone.up4(
            features["bottleneck"]
        )

        x = torch.cat(
            [x, features["enc4"]],
            dim=1,
        )

        x = self.backbone.dec4(x)

        x = self.backbone.up3(x)

        x = torch.cat(
            [x, features["enc3"]],
            dim=1,
        )

        x = self.backbone.dec3(x)

        x = self.backbone.up2(x)

        x = torch.cat(
            [x, features["enc2"]],
            dim=1,
        )

        x = self.backbone.dec2(x)

        x = self.backbone.up1(x)

        x = torch.cat(
            [x, features["enc1"]],
            dim=1,
        )

        x = self.backbone.dec1(x)

        segmentation_logits = self.backbone.final_conv(x)

        reliability_logits = self.reliability_head(x)

        return segmentation_logits, reliability_logits

    def _joint_four_modality_features(self, images):

        """
        Original joint U-Net encoder.

        Input:
            (B, 4, D, H, W)

        All four modalities are processed together.
        """

        with torch.no_grad():

            features = self.backbone.forward_features(
                images
            )

        return features

    def _missing_modality_features(
        self,
        images,
        modality_mask,
    ):

        """
        Existing MC-Prompt feature completion pathway.

        Each available modality is encoded separately.
        Missing target modality features are translated
        using the pretrained cross-modality prompt bank.
        """

        available = [
            i
            for i in range(4)
            if bool(
                (modality_mask[:, i] > 0.5).all()
            )
        ]

        if not available:
            raise ValueError(
                "At least one MRI modality must be available."
            )

        source_features = {}

        with torch.no_grad():

            for modality_index in available:

                single_modality_input = torch.zeros_like(
                    images
                )

                single_modality_input[
                    :,
                    modality_index:modality_index + 1,
                ] = images[
                    :,
                    modality_index:modality_index + 1,
                ]

                source_name = MODALITIES[modality_index]

                source_features[source_name] = (
                    self.backbone.forward_features(
                        single_modality_input
                    )
                )

        # Construct native or translated target streams.
        target_streams = {
            name: {}
            for name in FEATURE_NAMES
        }

        for target_index, target_name in enumerate(MODALITIES):

            if target_index in available:

                native_features = source_features[target_name]

                for level in FEATURE_NAMES:

                    target_streams[level][target_index] = (
                        native_features[level]
                    )

            else:

                translated_per_level = {
                    level: []
                    for level in FEATURE_NAMES
                }

                for source_index in available:

                    source_name = MODALITIES[source_index]

                    translated = self.prompt_bank(
                        source_name,
                        target_name,
                        source_features[source_name],
                    )

                    for level in FEATURE_NAMES:

                        translated_per_level[level].append(
                            translated[level]
                        )

                for level in FEATURE_NAMES:

                    target_streams[level][target_index] = (
                        torch.stack(
                            translated_per_level[level],
                            dim=0,
                        ).mean(dim=0)
                    )

        # Fuse the four target streams at each feature level.
        fused_features = {}
        fusion_weights = {}

        for level in FEATURE_NAMES:

            ordered_streams = [
                target_streams[level][index]
                for index in range(4)
            ]

            candidates = torch.stack(
                ordered_streams,
                dim=1,
            )

            fused_features[level], fusion_weights[level] = (
                self.gates[level](candidates)
            )

        return fused_features, fusion_weights

    def forward(self, images, modality_mask):

        """
        images:
            (B, 4, D, H, W)

        modality_mask:
            (B, 4)

        Missing modalities must already be zeroed.

        Returns:
            segmentation_logits
            reliability_logits
            fusion_weights
            pathway
        """

        if images.ndim != 5 or images.shape[1] != 4:

            raise ValueError(
                f"Expected images (B,4,D,H,W), got {images.shape}"
            )

        if modality_mask.shape != (images.shape[0], 4):

            raise ValueError(
                "modality_mask must have shape (B,4)."
            )

        # This implementation requires a common mask per batch.
        if not torch.all(
            (modality_mask > 0.5)
            == (modality_mask[0:1] > 0.5)
        ):

            raise ValueError(
                "All samples in a batch must have the same "
                "modality mask. Use batch_size=1."
            )

        available_count = int(
            (modality_mask[0] > 0.5).sum().item()
        )

        if available_count == 0:

            raise ValueError(
                "At least one MRI modality must be present."
            )

        self.backbone.eval()
        self.prompt_bank.eval()

        # ----------------------------------------------------
        # PATHWAY A: ALL FOUR MODALITIES
        # ----------------------------------------------------

        if available_count == 4:

            features = self._joint_four_modality_features(
                images
            )

            fusion_weights = {}

            pathway = "joint_four_modality"

        # ----------------------------------------------------
        # PATHWAY B: MISSING MODALITIES
        # ----------------------------------------------------

        else:

            features, fusion_weights = (
                self._missing_modality_features(
                    images,
                    modality_mask,
                )
            )

            pathway = "mc_prompt_feature_completion"

        # ----------------------------------------------------
        # SHARED DECODER AND RELIABILITY HEAD
        # ----------------------------------------------------

        segmentation_logits, reliability_logits = (
            self._decode(features)
        )

        return {
            "segmentation_logits": segmentation_logits,
            "reliability_logits": reliability_logits,
            "fusion_weights": fusion_weights,
            "pathway": pathway,
        }
