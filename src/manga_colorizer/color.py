"""CIELAB color space conversions and sparse color-hint sampling."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from skimage import color as skcolor

# Normalization constants mapping CIELAB to [-1, 1]:
# In scikit-image, L is in [0, 100] and a, b are roughly in [-110, 110].
L_OFFSET: float = 50.0
L_SCALE: float = 50.0
AB_SCALE: float = 110.0


def rgb_to_lab_tensors(rgb: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert an RGB uint8 image into normalized (L, ab) float32 tensors.

    Args:
        rgb: uint8 NumPy array of shape (H, W, 3) with values in [0, 255].

    Returns:
        l_tensor:  float32 tensor of shape (1, H, W) normalized to [-1, 1].
        ab_tensor: float32 tensor of shape (2, H, W) normalized & clamped to [-1, 1].
    """
    Lab = skcolor.rgb2lab(rgb)
    L, ab = Lab[:, :, 0], Lab[:, :, 1:]
    L_norm = (L - L_OFFSET) / L_SCALE
    ab_norm = ab / AB_SCALE
    ab_norm = np.clip(ab_norm, -1.0, 1.0)
    l_tensor = torch.from_numpy(L_norm).float().unsqueeze(0)
    ab_tensor = torch.from_numpy(ab_norm).float().permute(2, 0, 1)
    return (l_tensor, ab_tensor)


def lab_tensors_to_rgb(l_tensor: torch.Tensor, ab_tensor: torch.Tensor) -> np.ndarray:
    """Fuse normalized `L` and `ab` tensors back into a sharp uint8 RGB image.

    Supports high-resolution lineart preservation: if `ab_tensor` was predicted at a
    lower resolution (e.g. 512x512) than the original page `l_tensor` (e.g. 2048x1440),
    `ab_tensor` is bilinearly upsampled to match `l_tensor` before LAB -> RGB conversion.

    Args:
        l_tensor:  float32 tensor of shape (1, H_full, W_full) in [-1, 1].
        ab_tensor: float32 tensor of shape (2, H_low, W_low) in [-1, 1].

    Returns:
        rgb: uint8 NumPy array of shape (H_full, W_full, 3) in [0, 255].
    """
    l_tensor = l_tensor.detach().cpu().float()
    ab_tensor = ab_tensor.detach().cpu().float()
    if ab_tensor.shape[1:] != l_tensor.shape[1:]:
        ab_tensor = F.interpolate(
            ab_tensor.unsqueeze(0),
            l_tensor.shape[1:],
            mode="bilinear",
            align_corners=False).squeeze(0)
    L = l_tensor * L_SCALE + L_OFFSET
    ab = ab_tensor * AB_SCALE
    Lab = torch.cat((L, ab), dim=0).permute(1, 2, 0).numpy()
    rgb = np.clip(skcolor.lab2rgb(Lab) * 255, 0, 255).astype(np.uint8)
    return rgb


def sample_color_hints(
    ab_target: torch.Tensor,
    num_hints: int,
    patch_radius: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate user color clicks by revealing `num_hints` small patches from ground-truth `ab`.

    Args:
        ab_target:    Ground-truth chrominance tensor of shape (2, H, W) in [-1, 1].
        num_hints:    Number of color dots to reveal (0 = pure automatic colorization mode).
        patch_radius: Half-size of each hint dot (`radius=1` -> up to 3x3 pixel dot).

    Returns:
        hint_ab:   Tensor of shape (2, H, W) — ground-truth `ab` at hint pixels, 0.0 elsewhere.
        hint_mask: Tensor of shape (1, H, W) — 1.0 at hint pixels, 0.0 elsewhere.
    """
    hint_ab = torch.zeros_like(ab_target)
    _, H, W = ab_target.shape
    hint_mask = torch.zeros((1, H, W), dtype=ab_target.dtype, device=ab_target.device)
    if num_hints <= 0: return (hint_ab, hint_mask)
    x_min, x_max = 0, W
    y_min, y_max = 0, H
    rng = np.random.default_rng()
    arr_int = rng.integers([y_min, x_min], [y_max, x_max], size=(num_hints, 2))
    hint_coords = [tuple(row) for row in arr_int.tolist()]
    for (y, x) in hint_coords:
        y0, y1 = max(0, y-patch_radius), min(H, y+patch_radius+1)
        x0, x1 = max(0, x-patch_radius), min(W, x+patch_radius+1)
        hint_ab[:, y0:y1, x0:x1] = ab_target[:, y0:y1, x0:x1]
        hint_mask[:, y0:y1, x0:x1] = 1.0
    return (hint_ab, hint_mask)
