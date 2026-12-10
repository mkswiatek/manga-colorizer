"""Unit tests for colorization losses."""

from __future__ import annotations

import torch

from manga_colorizer.losses import l1_color_loss


def test_l1_color_loss() -> None:
    pred = torch.zeros((2, 2, 16, 16), requires_grad=True)
    target = torch.ones((2, 2, 16, 16)) * 0.5
    loss = l1_color_loss(pred, target)
    assert torch.isclose(loss, torch.tensor(0.5))
    loss.backward()
    assert pred.grad is not None
