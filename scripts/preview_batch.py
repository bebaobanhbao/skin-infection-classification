#!/usr/bin/env python3
"""Lưu một batch đã transform để kiểm tra trực quan Phase 1."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import yaml
from PIL import Image, ImageDraw
from torchvision.utils import make_grid


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    DISEASE_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    SkinDiseaseDataset,
    TransformConfig,
    build_transform,
    create_dataloader,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Save a transformed batch preview.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "data_preview_train.jpg",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    transform_config = TransformConfig.from_mapping(config.get("transform"))
    configured_root = Path(config.get("data_root", "outputs/resize"))
    data_root = (
        configured_root
        if configured_root.is_absolute()
        else PROJECT_ROOT / configured_root
    )

    torch.manual_seed(args.seed)
    dataset = SkinDiseaseDataset(
        data_root=data_root,
        split=args.split,
        transform=build_transform(args.split, transform_config),
    )
    loader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        num_workers=0,
        shuffle=args.split == "train",
        seed=args.seed,
    )
    images, _, disease_labels = next(iter(loader))

    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    images = (images.cpu() * std + mean).clamp(0, 1)
    grid = make_grid(images, nrow=4, padding=24, pad_value=1.0)
    grid_image = Image.fromarray(
        (grid.permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    )

    draw = ImageDraw.Draw(grid_image)
    cell_width = transform_config.image_size + 24
    cell_height = transform_config.image_size + 24
    for index, label in enumerate(disease_labels.tolist()):
        column = index % 4
        row = index // 4
        x = 24 + column * cell_width
        y = 5 + row * cell_height
        draw.text((x, y), DISEASE_CLASSES[label], fill=(0, 0, 0))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid_image.save(args.output, quality=92)
    print(f"Saved preview: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
