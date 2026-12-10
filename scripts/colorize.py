"""High-resolution manga page inference script."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from manga_colorizer.color import lab_tensors_to_rgb, rgb_to_lab_tensors
from manga_colorizer.model import UNet


@torch.no_grad()
def colorize_page(
    model: UNet,
    image_path: Path,
    device: torch.device,
    inference_size: int = 512,
) -> np.ndarray:
    """Colorize a full-resolution manga page while keeping original sharp lineart.

    Key trick: the network predicts `ab` chrominance at `inference_size x inference_size`
    (fast even on a laptop CPU!), and `lab_tensors_to_rgb` upsamples only `ab` to fuse it
    with the untouched full-resolution luminance `L` channel.
    """
    model.eval()
    with Image.open(image_path) as img:
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    l_full, _ = rgb_to_lab_tensors(rgb)

    l_low = F.interpolate(
        l_full.unsqueeze(0),
        size=(inference_size, inference_size),
        mode="bilinear",
        align_corners=False,
    )
    empty_hints = torch.zeros(
        (1, 3, inference_size, inference_size),
        dtype=l_low.dtype,
        device=l_low.device,
    )
    model_input = torch.cat([l_low, empty_hints], dim=1)

    pred_ab = model(model_input.to(device)).squeeze(0).cpu()
    return lab_tensors_to_rgb(l_full, pred_ab)


def main() -> None:
    parser = argparse.ArgumentParser(description="Colorize a black-and-white manga page.")
    parser.add_argument("--input", type=Path, required=True, help="Input manga page (.png/.jpg).")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained UNet weights (.pt).")
    parser.add_argument("--output", type=Path, default=Path("outputs/colored.png"))
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--inference-size", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(base_channels=args.base_channels).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))

    colored_rgb = colorize_page(model, args.input, device=device, inference_size=args.inference_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colored_rgb).save(args.output)
    print(f"Saved colored page to {args.output}")


if __name__ == "__main__":
    main()
