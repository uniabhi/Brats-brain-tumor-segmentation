"""
U-Net architecture for 2D brain tumour segmentation.

Reference:
  Ronneberger, O., Fischer, P. and Brox, T. (2015)
  'U-Net: Convolutional networks for biomedical image segmentation',
  MICCAI 2015, LNCS vol. 9351, pp. 234-241.

Architecture:
  - 4-level encoder-decoder with skip connections
  - Each encoder block: 2x (Conv3x3 -> BatchNorm -> ReLU) + MaxPool2x2
  - Bottleneck: 2x (Conv3x3 -> BatchNorm -> ReLU)
  - Each decoder block: TransposeConv2x2 -> Concat skip -> 2x (Conv3x3 -> BN -> ReLU)
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two consecutive 3x3 convolutions with BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    """Encoder block: ConvBlock followed by 2x2 MaxPool."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        features = self.conv(x)
        pooled = self.pool(features)
        return features, pooled


class Decoder(nn.Module):
    """Decoder block: TransposeConv upsample -> Concat skip -> ConvBlock."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.conv = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle size mismatch (if input is not perfectly divisible)
        if x.shape != skip.shape:
            x = nn.functional.interpolate(
                x, size=skip.shape[2:], mode="bilinear", align_corners=True
            )
        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class UNet(nn.Module):
    """
    Standard U-Net with 4 encoder levels.

    Args:
        in_channels: number of input channels (1 for FLAIR, 2 for FLAIR+T1ce)
        num_classes: number of output segmentation classes
        base_filters: number of filters in the first encoder block
    """

    def __init__(self, in_channels=1, num_classes=4, base_filters=64):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = Encoder(in_channels, f)       # 64
        self.enc2 = Encoder(f, f * 2)             # 128
        self.enc3 = Encoder(f * 2, f * 4)         # 256
        self.enc4 = Encoder(f * 4, f * 8)         # 512

        # Bottleneck
        self.bottleneck = ConvBlock(f * 8, f * 16)  # 1024

        # Decoder
        self.dec4 = Decoder(f * 16, f * 8)
        self.dec3 = Decoder(f * 8, f * 4)
        self.dec2 = Decoder(f * 4, f * 2)
        self.dec1 = Decoder(f * 2, f)

        # Final 1x1 convolution
        self.final_conv = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder path
        skip1, x = self.enc1(x)
        skip2, x = self.enc2(x)
        skip3, x = self.enc3(x)
        skip4, x = self.enc4(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder path
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)

        # Output
        return self.final_conv(x)


if __name__ == "__main__":
    # Quick test
    model = UNet(in_channels=1, num_classes=4)
    x = torch.randn(2, 1, 128, 128)
    out = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")
