#!/usr/bin/env python3
"""Kiểm tra kích thước gốc của ảnh trong ``outputs/anhkemchatluong``.

Script chỉ đọc ảnh và xuất CSV; không resize, ghi đè hoặc xóa ảnh.
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CSV_FIELDS = (
    "image_path",
    "split",
    "disease",
    "filename",
    "extension",
    "width",
    "height",
    "short_side",
    "long_side",
    "aspect_ratio",
    "below_224",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check original dimensions of copied low-quality images."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "anhkemchatluong",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "metadata"
        / "anhkemchatluong_image_sizes.csv",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=224,
        help="Flag images whose width or height is below this value.",
    )
    return parser


def collect_sizes(input_root: Path, threshold: int) -> List[Dict[str, object]]:
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input folder does not exist: {input_root}")

    rows: List[Dict[str, object]] = []
    for path in sorted(input_root.glob("*/*/*")):
        if not path.is_file() or path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
            continue
        relative = path.relative_to(input_root)
        if len(relative.parts) != 3:
            raise ValueError(
                f"Expected <split>/<disease>/<filename>, got: {relative}"
            )
        split, disease, filename = relative.parts
        try:
            with Image.open(path) as image:
                width, height = image.size
        except (OSError, ValueError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Cannot read image: {path}") from error

        short_side = min(width, height)
        long_side = max(width, height)
        rows.append(
            {
                "image_path": path.resolve()
                .relative_to(PROJECT_ROOT.resolve())
                .as_posix(),
                "split": split,
                "disease": disease,
                "filename": filename,
                "extension": path.suffix.lower(),
                "width": width,
                "height": height,
                "short_side": short_side,
                "long_side": long_side,
                "aspect_ratio": round(long_side / short_side, 4),
                "below_224": int(width < threshold or height < threshold),
            }
        )
    if not rows:
        raise ValueError(f"No supported images found in: {input_root}")
    return rows


def write_csv_atomic(output: Path, rows: List[Dict[str, object]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.",
        suffix=".tmp",
        dir=str(output.parent),
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, output)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    args = build_parser().parse_args()
    rows = collect_sizes(args.input_root, args.threshold)
    write_csv_atomic(args.output, rows)

    split_counts = Counter(str(row["split"]) for row in rows)
    below_count = sum(int(row["below_224"]) for row in rows)
    widths = [int(row["width"]) for row in rows]
    heights = [int(row["height"]) for row in rows]
    short_sides = [int(row["short_side"]) for row in rows]

    print(f"Images checked: {len(rows)}")
    for split, count in sorted(split_counts.items()):
        print(f"  {split}: {count}")
    print(f"Width range: {min(widths)}-{max(widths)} px")
    print(f"Height range: {min(heights)}-{max(heights)} px")
    print(f"Minimum short side: {min(short_sides)} px")
    print(f"Below {args.threshold}px: {below_count}")
    print(f"CSV: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
