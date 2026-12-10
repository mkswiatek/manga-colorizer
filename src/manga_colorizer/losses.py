"""Loss functions for manga colorization."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def l1_color_loss(pred_ab: torch.Tensor, target_ab: torch.Tensor) -> torch.Tensor:
    """Mean absolute error on normalized `ab` channels."""
    return F.l1_loss(pred_ab, target_ab)
