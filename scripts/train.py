"""Training script for Manga Colorizer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from manga_colorizer.dataset import MangaColorDataset
from manga_colorizer.losses import l1_color_loss
from manga_colorizer.model import UNet


@dataclass
class TrainConfig:
    data_dir: Path
    output_dir: Path = Path("checkpoints")
    image_size: int = 256
    base_channels: int = 32
    batch_size: int = 16
    epochs: int = 20
    lr: float = 2e-4
    num_workers: int = 2
    overfit_one: bool = False


def train_one_epoch(
    model: UNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Run one training epoch and return the average L1 loss."""
    model.train()
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    total_loss = 0.0
    for inputs, target_ab in loader:
        inputs = inputs.to(device)
        target_ab = target_ab.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            pred_ab = model(inputs)
            loss = l1_color_loss(pred_ab, target_ab)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: UNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    """Compute average validation L1 loss without tracking gradients."""
    model.eval()
    total_loss = 0.0
    for inputs, target_ab in loader:
        inputs = inputs.to(device)
        target_ab = target_ab.to(device)
        pred_ab = model(inputs)
        loss = l1_color_loss(pred_ab, target_ab)
        total_loss += loss.item()
    return total_loss / len(loader)


def run_training(cfg: TrainConfig) -> None:
    """Set up dataset, model, optimizer, and checkpointing loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    if cfg.overfit_one:
        full_ds = MangaColorDataset(
            cfg.data_dir,
            image_size=cfg.image_size,
            augment=False,
            no_hint_prob=1.0,
        )
        dataset = torch.utils.data.Subset(full_ds, [0])
    else:
        dataset = MangaColorDataset(cfg.data_dir, image_size=cfg.image_size)

    loader = DataLoader(
        dataset,
        batch_size=1 if cfg.overfit_one else cfg.batch_size,
        shuffle=not cfg.overfit_one,
        num_workers=0 if cfg.overfit_one else cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model = UNet(base_channels=cfg.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    for epoch in range(1, cfg.epochs + 1):
        avg_loss = train_one_epoch(model, loader, optimizer, device)
        print(f"Epoch {epoch:03d}/{cfg.epochs:03d} | L1 loss: {avg_loss:.4f}")
        torch.save(model.state_dict(), cfg.output_dir / "unet_latest.pt")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train CIELAB U-Net manga colorizer.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder with RGB training images.")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--overfit-one",
        action="store_true",
        help="Debug mode: memorize a single image on CPU/GPU to verify the pipeline.",
    )
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    run_training(parse_args())
