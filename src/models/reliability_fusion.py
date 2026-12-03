from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.unet3d import UNet3D
from src.models.modality_prompt import (
    CrossModalityPromptBank, MODALITIES, FEATURE_CHANNELS
)

FEATURE_NAMES = ("enc1", "enc2", "enc3", "enc4", "bottleneck")


class FeatureGate(nn.Module):
    """Predicts one fusion weight per modality stream at each feature level."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 4, 8)
        self.scorer = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, candidates):
        # candidates: (B, 4, C, D, H, W)
        pooled = candidates.mean(dim=(-1, -2, -3))  # (B,4,C)
        scores = self.scorer(pooled).squeeze(-1)    # (B,4)
        weights = torch.softmax(scores, dim=1)
        fused = (
            candidates * weights[:, :, None, None, None, None]
        ).sum(dim=1)
        return fused, weights


class ReliabilityAwareSegmenter(nn.Module):
    """
    Frozen encoder + frozen cross-modality prompts + learned feature gates,
    trainable U-Net decoder, and a voxel-level reliability prediction head.
    """
    def __init__(self, backbone, prompt_bank):
        super().__init__()
        self.backbone = backbone
        self.prompt_bank = prompt_bank

        for p in self.backbone.parameters():
            p.requires_grad = False
        for p in self.prompt_bank.parameters():
            p.requires_grad = False

        channels = FEATURE_CHANNELS
        self.gates = nn.ModuleDict({
            name: FeatureGate(channels[name]) for name in FEATURE_NAMES
        })

        # Fine-tune the original decoder for the fused features.
        for module_name in (
            "up4", "dec4", "up3", "dec3",
            "up2", "dec2", "up1", "dec1", "final_conv"
        ):
            for p in getattr(self.backbone, module_name).parameters():
                p.requires_grad = True

        self.reliability_head = nn.Sequential(
            nn.Conv3d(16, 8, kernel_size=3, padding=1),
            nn.GroupNorm(4, 8),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 1, kernel_size=1),
        )

    def train(self, mode=True):
        super().train(mode)
        # Encoder and prompts must stay in inference mode.
        self.backbone.eval()
        self.prompt_bank.eval()
        return self

    def _decode(self, f):
        x = self.backbone.up4(f["bottleneck"])
        x = torch.cat([x, f["enc4"]], dim=1)
        x = self.backbone.dec4(x)

        x = self.backbone.up3(x)
        x = torch.cat([x, f["enc3"]], dim=1)
        x = self.backbone.dec3(x)

        x = self.backbone.up2(x)
        x = torch.cat([x, f["enc2"]], dim=1)
        x = self.backbone.dec2(x)

        x = self.backbone.up1(x)
        x = torch.cat([x, f["enc1"]], dim=1)
        x = self.backbone.dec1(x)

        segmentation_logits = self.backbone.final_conv(x)
        reliability_logits = self.reliability_head(x)
        return segmentation_logits, reliability_logits

    def forward(self, images, modality_mask):
        """
        images: (B,4,D,H,W), already zeroed for missing modalities.
        modality_mask: (B,4), 1=present, 0=missing.
        """
        self.backbone.eval()
        self.prompt_bank.eval()
        b = images.shape[0]
        available = [
            i for i in range(4)
            if bool((modality_mask[:, i] > 0.5).any())
        ]
        if not available:
            raise ValueError("At least one MRI modality must be present.")

        # Each source is encoded independently using the matching input channel.
        source_features = {}
        with torch.no_grad():
            for i in available:
                x = torch.zeros_like(images)
                x[:, i:i+1] = images[:, i:i+1]
                source_features[MODALITIES[i]] = (
                    self.backbone.forward_features(x)
                )

        # Build one feature stream per target modality.
        target_streams = {name: {} for name in FEATURE_NAMES}
        for target_i, target_name in enumerate(MODALITIES):
            if target_i in available:
                native = source_features[target_name]
                for level in FEATURE_NAMES:
                    target_streams[level][target_i] = native[level]
            else:
                translated_per_level = {level: [] for level in FEATURE_NAMES}
                for source_i in available:
                    source_name = MODALITIES[source_i]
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
                    target_streams[level][target_i] = torch.stack(
                        translated_per_level[level], dim=0
                    ).mean(dim=0)

        fused = {}
        gate_weights = {}
        for level in FEATURE_NAMES:
            ordered = [
                target_streams[level][i]
                for i in range(4)
            ]
            candidates = torch.stack(ordered, dim=1)
            fused[level], gate_weights[level] = self.gates[level](
                candidates
            )

        seg_logits, rel_logits = self._decode(fused)
        return {
            "segmentation_logits": seg_logits,
            "reliability_logits": rel_logits,
            "fusion_weights": gate_weights,
        }
