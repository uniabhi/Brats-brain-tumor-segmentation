"""
Attention U-Net architecture for 2D brain tumour segmentation.

Reference:
  Oktay, O. et al. (2018)
  'Attention U-Net: Learning where to look for the pancreas',
  arXiv preprint arXiv:1804.03999.

Architecture:
  Identical to U-Net but with Attention Gates added at each skip connection.
  The attention gate learns to focus on relevant spatial regions, suppressing
  irrelevant feature responses before concatenation with the decoder path.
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


class AttentionGate(nn.Module):
    """
    Attention Gate as described in Oktay et al. (2018).

    Computes spatial attention coefficients from the gating signal (decoder)
    and the skip connection (encoder), then multiplies the skip features
    by the attention map.

    Args:
        gate_channels: channels in the gating signal (from decoder / upsample)
        skip_channels: channels in the skip connection (from encoder)
        inter_channels: intermediate channels for the attention computation
    """

    def __init__(self, gate_channels, skip_channels, inter_channels):
        super().__init__()
        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        """
        Args:
            gate: gating signal from decoder (lower resolution, upsampled)
            skip: skip connection from encoder (higher resolution)
        Returns:
            Attention-weighted skip features
        """
        g = self.W_gate(gate)
        s = self.W_skip(skip)

        # Align spatial dimensions if necessary
        if g.shape[2:] != s.shape[2:]:
            g = nn.functional.interpolate(
                g, size=s.shape[2:], mode="bilinear", align_corners=True
            )

        # Additive attention
        combined = self.relu(g + s)
        alpha = self.psi(combined)  # (B, 1, H, W) attention coefficients

        return skip * alpha


class AttentionDecoder(nn.Module):
    """
    Decoder block with Attention Gate:
    TransposeConv -> AttentionGate on skip -> Concat -> ConvBlock.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.attention = AttentionGate(
            gate_channels=out_channels,
            skip_channels=out_channels,
            inter_channels=out_channels // 2,
        )
        self.conv = ConvBlock(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.up(x)

        # Handle size mismatch
        if x.shape != skip.shape:
            x = nn.functional.interpolate(
                x, size=skip.shape[2:], mode="bilinear", align_corners=True
            )

        # Apply attention gate to skip connection
        skip_attended = self.attention(gate=x, skip=skip)

        # Concatenate and convolve
        x = torch.cat([skip_attended, x], dim=1)
        x = self.conv(x)
        return x


class AttentionUNet(nn.Module):
    """
    Attention U-Net with 4 encoder levels.

    Identical backbone to U-Net, with Attention Gates added at each
    decoder-encoder skip connection.

    Args:
        in_channels: number of input channels (1 for FLAIR, 2 for FLAIR+T1ce)
        num_classes: number of output segmentation classes
        base_filters: number of filters in the first encoder block
    """

    def __init__(self, in_channels=1, num_classes=4, base_filters=64):
        super().__init__()
        f = base_filters

        # Encoder (shared architecture with U-Net)
        self.enc1 = Encoder(in_channels, f)
        self.enc2 = Encoder(f, f * 2)
        self.enc3 = Encoder(f * 2, f * 4)
        self.enc4 = Encoder(f * 4, f * 8)

        # Bottleneck
        self.bottleneck = ConvBlock(f * 8, f * 16)

        # Decoder with Attention Gates
        self.dec4 = AttentionDecoder(f * 16, f * 8)
        self.dec3 = AttentionDecoder(f * 8, f * 4)
        self.dec2 = AttentionDecoder(f * 4, f * 2)
        self.dec1 = AttentionDecoder(f * 2, f)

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

        # Decoder path with attention
        x = self.dec4(x, skip4)
        x = self.dec3(x, skip3)
        x = self.dec2(x, skip2)
        x = self.dec1(x, skip1)

        # Output
        return self.final_conv(x)


if __name__ == "__main__":
    # Quick test
    model = AttentionUNet(in_channels=1, num_classes=4)
    x = torch.randn(2, 1, 128, 128)
    out = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {sum(p.numel() for p in model.parameters()):,}")
