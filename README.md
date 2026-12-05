# Manga Colorizer

Manga and lineart colorization in PyTorch using a CIELAB U-Net generator with optional sparse color hints and PatchGAN adversarial refinement.

Original high-resolution luminance (`L`) is preserved untouched while chrominance (`ab`) is predicted at lower resolution and bilinearly fused back, keeping ink lines and text crisp even on CPU inference.

## Setup

```bash
uv sync
uv run pytest
```

## Project Structure

- `src/manga_colorizer/model.py` — `DoubleConv`, `UNet` generator, and `PatchDiscriminator`
- `src/manga_colorizer/color.py` — `RGB <-> CIELAB` tensor conversions and sparse hint sampling
- `src/manga_colorizer/dataset.py` — self-supervised `MangaColorDataset` with hint simulation
- `src/manga_colorizer/losses.py` — L1 baseline, VGG perceptual, and hinge GAN losses
- `scripts/train.py` — training loop (supports `bfloat16` mixed precision on CUDA and `--overfit-one` sanity check)
- `scripts/colorize.py` — full-resolution manga page colorization
