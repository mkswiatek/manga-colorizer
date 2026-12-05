"""Neural network architectures for manga colorization."""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive (Conv2d 3x3 -> BatchNorm2d -> ReLU) blocks.

    Spatial dimensions (H, W) stay unchanged thanks to padding=1.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, in_channels, H, W) -> (B, out_channels, H, W)."""
        return self.block(x)


class UNet(nn.Module):
    """U-Net generator predicting normalized CIELAB `ab` channels in [-1, 1].

    Default input channels (4):
      - channel 0: normalized luminance `L` in [-1, 1]
      - channels 1..2: sparse `ab` color hints in [-1, 1] (0.0 where no hint is given)
      - channel 3: binary hint mask (1.0 where a hint is placed, 0.0 elsewhere)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 2,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c = base_channels

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = DoubleConv(in_channels, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.enc4 = DoubleConv(c * 4, c * 8)
        self.bottleneck = DoubleConv(c * 8, c * 16)
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c * 2, c)
        self.head = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict `ab` chrominance: (B, in_channels, H, W) -> (B, out_channels, H, W)."""
        e1 = self.enc1(x)
        e1p = self.pool(e1)
        e2 = self.enc2(e1p)
        e2p = self.pool(e2)
        e3 = self.enc3(e2p)
        e3p = self.pool(e3)
        e4 = self.enc4(e3p)
        b = self.bottleneck(self.pool(e4))
        u4 = self.up4(b)
        u4c = torch.cat([u4, e4], dim=1)
        d4 = self.dec4(u4c)
        u3 = self.up3(d4)
        u3c = torch.cat([u3, e3], dim=1)
        d3 = self.dec3(u3c)
        u2 = self.up2(d3)
        u2c = torch.cat([u2, e2], dim=1)
        d2 = self.dec2(u2c)
        u1 = self.up1(d2)
        u1c = torch.cat([u1, e1], dim=1)
        d1 = self.dec1(u1c)
        return torch.tanh(self.head(d1))
