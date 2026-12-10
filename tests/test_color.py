"""Unit tests for CIELAB conversions and color hint sampling."""

from __future__ import annotations

import numpy as np
import torch

from manga_colorizer.color import (
    lab_tensors_to_rgb,
    rgb_to_lab_tensors,
    sample_color_hints,
)


def test_rgb_lab_roundtrip() -> None:
    rng = np.random.default_rng(42)
    rgb = rng.integers(20, 235, size=(64, 80, 3), dtype=np.uint8)

    l_tensor, ab_tensor = rgb_to_lab_tensors(rgb)
    assert l_tensor.shape == (1, 64, 80)
    assert ab_tensor.shape == (2, 64, 80)
    assert l_tensor.dtype == torch.float32 and ab_tensor.dtype == torch.float32
    assert l_tensor.min() >= -1.01 and l_tensor.max() <= 1.01
    assert ab_tensor.min() >= -1.0 and ab_tensor.max() <= 1.0

    reconstructed = lab_tensors_to_rgb(l_tensor, ab_tensor)
    assert reconstructed.shape == (64, 80, 3)
    assert reconstructed.dtype == np.uint8
    mean_diff = np.abs(reconstructed.astype(np.float32) - rgb.astype(np.float32)).mean()
    assert mean_diff < 2.5


def test_high_res_lineart_fusion() -> None:
    l_high = torch.zeros((1, 200, 140), dtype=torch.float32)
    ab_low = torch.full((2, 64, 64), 0.25, dtype=torch.float32)
    fused = lab_tensors_to_rgb(l_high, ab_low)
    assert fused.shape == (200, 140, 3)
    assert fused.dtype == np.uint8


def test_sample_color_hints_zero_and_nonzero() -> None:
    ab = torch.full((2, 32, 32), 0.5, dtype=torch.float32)

    hint_ab_zero, mask_zero = sample_color_hints(ab, num_hints=0)
    assert hint_ab_zero.shape == (2, 32, 32)
    assert mask_zero.shape == (1, 32, 32)
    assert torch.count_nonzero(hint_ab_zero) == 0
    assert torch.count_nonzero(mask_zero) == 0

    hint_ab, mask = sample_color_hints(ab, num_hints=4, patch_radius=1)
    assert mask.sum() > 0
    revealed = mask.expand_as(ab) > 0.5
    assert torch.allclose(hint_ab[revealed], ab[revealed])
    assert torch.count_nonzero(hint_ab[~revealed]) == 0
