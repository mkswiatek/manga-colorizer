"""PyTorch Dataset for self-supervised manga and illustration colorization."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from manga_colorizer.color import rgb_to_lab_tensors, sample_color_hints

IMAGE_EXTENSIONS: set[str] = {".png", ".jpg", ".jpeg", ".webp"}


class MangaColorDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Loads colored illustrations/manga pages and builds (input_4ch, target_ab) pairs.

    Input tensor shape:  (4, image_size, image_size) -> [L, hint_a, hint_b, hint_mask]
    Target tensor shape: (2, image_size, image_size) -> [a, b]
    """

    def __init__(
        self,
        root_dir: str | Path,
        image_size: int = 256,
        augment: bool = True,
        no_hint_prob: float = 0.3,
        max_hints: int = 15,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.augment = augment
        self.no_hint_prob = no_hint_prob
        self.max_hints = max_hints

        self.image_paths = sorted(p for p in self.root_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise ValueError(f"No images found in {self.root_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.image_paths[index]) as img:
            img = img.convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        if self.augment is True and random.random() < 0.5:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        rgb = np.array(img, dtype=np.uint8)
        l_tensor, ab_target = rgb_to_lab_tensors(rgb)
        if random.random() < self.no_hint_prob or self.max_hints == 0:
            num_hints = 0
        else:
            num_hints = random.randint(1, self.max_hints)
        hint_ab, hint_mask = sample_color_hints(ab_target, num_hints)
        model_input = torch.cat((l_tensor, hint_ab, hint_mask), dim=0)
        return (model_input, ab_target)
