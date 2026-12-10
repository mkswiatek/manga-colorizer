"""Unit tests for MangaColorDataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from manga_colorizer.dataset import MangaColorDataset


def test_empty_directory_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        MangaColorDataset(tmp_path, image_size=64)


def test_dataset_loads_and_formats_pair(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for idx in range(3):
        img = rng.integers(0, 256, size=(90, 70, 3), dtype=np.uint8)
        Image.fromarray(img).save(tmp_path / f"sample_{idx}.png")

    ds = MangaColorDataset(tmp_path, image_size=64, augment=True, no_hint_prob=0.5, max_hints=5)
    assert len(ds) == 3

    model_input, ab_target = ds[0]
    assert model_input.shape == (4, 64, 64)
    assert ab_target.shape == (2, 64, 64)
