
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """
    Two consecutive 3D convolution blocks:
    Conv3D -> GroupNorm -> ReLU -> Conv3D -> GroupNorm -> ReLU
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv3d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class UNet3D(nn.Module):
    """
    3D U-Net for brain tumor segmentation.

    Input:  (B, 4, D, H, W)
    Output: (B, 3, D, H, W)

    Output channels:
        0 = WT
        1 = TC
        2 = ET

    forward_features() additionally exposes encoder features.
    """

    def __init__(self, in_channels=4, out_channels=3):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(in_channels, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Downsampling
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        #Decoder
        self.up4 = nn.ConvTranspose3d(256, 128, 2, 2)
        self.dec4 = DoubleConv(256, 128)
        
        self.up3 = nn.ConvTranspose3d(128, 64, 2, 2)
        self.dec3 = DoubleConv(128, 64)
        
        self.up2 = nn.ConvTranspose3d(64, 32, 2, 2)
        self.dec2 = DoubleConv(64, 32)
        
        self.up1 = nn.ConvTranspose3d(32, 16, 2, 2)
        self.dec1 = DoubleConv(32, 16)
        
        self.final_conv = nn.Conv3d(16, out_channels, 1)
        
    def forward_features(self, x):
        """
        Extract encoder and bottleneck features.

        Returns a dictionary:
            enc1:       (B, 16, D,    H,    W)
            enc2:       (B, 32, D/2,  H/2,  W/2)
            enc3:       (B, 64, D/4,  H/4,  W/4)
            enc4:       (B,128, D/8,  H/8,  W/8)
            bottleneck: (B,256, D/16, H/16, W/16)

        Input dimensions should be divisible by 16.
        """

        if x.ndim != 5:
            raise ValueError(
                f"Expected a 5D input (B,C,D,H,W), got {tuple(x.shape)}"
            )

        if x.shape[1] != 4:
            raise ValueError(
                f"Expected 4 MRI channels, got {x.shape[1]}"
            )

        if any(size % 16 != 0 for size in x.shape[2:]):
            raise ValueError(
                "Depth, height and width must be divisible by 16."
            )

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        return {
            "enc1": e1,
            "enc2": e2,
            "enc3": e3,
            "enc4": e4,
            "bottleneck": b
        }

    def forward(self, x):
        """
        Original segmentation forward pass.
        Output remains raw segmentation logits.
        """

        features = self.forward_features(x)

        e1 = features["enc1"]
        e2 = features["enc2"]
        e3 = features["enc3"]
        e4 = features["enc4"]
        b = features["bottleneck"]

        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.final_conv(d1)
