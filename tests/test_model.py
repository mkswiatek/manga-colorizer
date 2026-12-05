"""Unit tests for generator architecture."""

from __future__ import annotations

import torch

from manga_colorizer.model import DoubleConv, UNet


def test_double_conv_preserves_spatial_shape() -> None:
    block = DoubleConv(in_channels=4, out_channels=32)
    x = torch.randn(2, 4, 128, 128)
    out = block(x)
    assert out.shape == (2, 32, 128, 128)
    assert (out >= 0.0).all()


def test_unet_output_shape_and_tanh_range() -> None:
    model = UNet(in_channels=4, out_channels=2, base_channels=16)
    x = torch.randn(2, 4, 128, 128) * 5.0
    out = model(x)
    assert out.shape == (2, 2, 128, 128)
    assert out.min() >= -1.0 and out.max() <= 1.0
