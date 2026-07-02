#!/usr/bin/env python3
"""Xuất chỉ số chất lượng của từng ảnh thành CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_quality import QualityThresholds, export_image_quality_csv


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export one image-quality record per dataset image."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "images",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "data.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "metadata"
        / "image_quality_per_image.csv",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    thresholds = QualityThresholds.from_mapping(config.get("quality"))
    result = export_image_quality_csv(args.data_root, args.output, thresholds)

    print(f"Images exported: {result['total_images']}")
    for status, count in result["status_counts"].items():
        print(f"  {status}: {count}")
    for reason, count in result["reason_counts"].items():
        print(f"  {reason}: {count}")
    print(f"CSV: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
