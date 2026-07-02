#!/usr/bin/env python3
"""Tạo dataset 224x224 mới theo quy tắc kích thước.

Quy tắc:
- Cạnh ngắn < 128 px: không đưa vào dataset output.
- Ảnh vuông, cạnh >= 128 px: resize trực tiếp về 224x224.
- Ảnh chữ nhật, cạnh ngắn >= 128 px: resize giữ tỷ lệ và padding ở giữa.

Ảnh copy ra file data resize
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image, ImageOps, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_PADDING_COLOR = (124, 116, 104)  # mean ImageNet x 255
OUTPUT_SIZE = 224
MINIMUM_SHORT_SIDE = 128
MANIFEST_FIELDS = (
    "source_path",
    "output_path",
    "split",
    "disease",
    "filename",
    "status",
    "original_width",
    "original_height",
    "original_short_side",
    "content_width",
    "content_height",
    "padding_left",
    "padding_top",
    "padding_right",
    "padding_bottom",
)


def parse_color(value: str) -> Tuple[int, int, int]:
    try:
        channels = tuple(int(channel.strip()) for channel in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Color must contain three integers") from error
    if len(channels) != 3 or any(channel < 0 or channel > 255 for channel in channels):
        raise argparse.ArgumentTypeError("Color must be R,G,B with values in [0,255]")
    return channels


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a 224x224 dataset using resize and letterbox padding."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "images",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "resize",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "metadata" / "resize_manifest.csv",
    )
    parser.add_argument("--size", type=int, default=OUTPUT_SIZE)
    parser.add_argument(
        "--minimum-short-side",
        type=int,
        default=MINIMUM_SHORT_SIDE,
    )
    parser.add_argument(
        "--padding-color",
        type=parse_color,
        default=DEFAULT_PADDING_COLOR,
        metavar="R,G,B",
    )
    return parser


def discover_images(input_root: Path) -> List[Path]:
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input dataset does not exist: {input_root}")
    images = [
        path
        for path in sorted(input_root.glob("*/*/*"))
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]
    if not images:
        raise ValueError(f"No supported images found in: {input_root}")
    return images


def resize_square(image: Image.Image, size: int) -> Image.Image:
    return image.resize((size, size), Image.Resampling.LANCZOS)


def resize_with_padding(
    image: Image.Image,
    size: int,
    padding_color: Tuple[int, int, int],
) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int, int, int]]:
    """Fit ảnh vào canvas vuông, giữ tỷ lệ và trả kích thước/padding."""

    width, height = image.size
    scale = min(size / width, size / height)
    content_width = min(size, max(1, round(width * scale)))
    content_height = min(size, max(1, round(height * scale)))
    resized = image.resize(
        (content_width, content_height),
        Image.Resampling.LANCZOS,
    )

    left = (size - content_width) // 2
    top = (size - content_height) // 2
    right = size - content_width - left
    bottom = size - content_height - top
    canvas = Image.new("RGB", (size, size), padding_color)
    canvas.paste(resized, (left, top))
    return canvas, (content_width, content_height), (left, top, right, bottom)


def save_image(image: Image.Image, destination: Path) -> None:
    """Ghi từng ảnh atomically với định dạng theo extension đích."""

    formats = {
        ".jpg": "JPEG",
        ".jpeg": "JPEG",
        ".png": "PNG",
        ".bmp": "BMP",
        ".webp": "WEBP",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=str(destination.parent),
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        save_options: Dict[str, object] = {}
        if destination.suffix.lower() in {".jpg", ".jpeg", ".webp"}:
            save_options["quality"] = 95
        if destination.suffix.lower() in {".jpg", ".jpeg"}:
            save_options["subsampling"] = 0
        image.save(
            temporary_path,
            format=formats[destination.suffix.lower()],
            **save_options,
        )
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def process_dataset(
    input_root: Path,
    output_root: Path,
    size: int,
    minimum_short_side: int,
    padding_color: Tuple[int, int, int],
) -> List[Dict[str, object]]:
    if size <= 0 or minimum_short_side <= 0:
        raise ValueError("size and minimum_short_side must be positive")
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(
            f"Output already exists: {output_root}. "
            "Choose another --output-root or remove the old generated dataset."
        )
    if output_root == input_root:
        raise ValueError("output_root must differ from input_root")

    staging_root = output_root.with_name(f".{output_root.name}.staging")
    if staging_root.exists():
        raise FileExistsError(f"Staging folder already exists: {staging_root}")

    rows: List[Dict[str, object]] = []
    try:
        for source in discover_images(input_root):
            relative = source.relative_to(input_root)
            if len(relative.parts) != 3:
                raise ValueError(
                    f"Expected <split>/<disease>/<filename>, got: {relative}"
                )
            split, disease, filename = relative.parts
            output_relative = relative
            destination = staging_root / output_relative

            try:
                with Image.open(source) as opened:
                    image = ImageOps.exif_transpose(opened).convert("RGB")
                    width, height = image.size
                    short_side = min(width, height)

                    base_row: Dict[str, object] = {
                        "source_path": source.relative_to(PROJECT_ROOT).as_posix(),
                        "output_path": (
                            output_root / output_relative
                        ).relative_to(PROJECT_ROOT).as_posix(),
                        "split": split,
                        "disease": disease,
                        "filename": filename,
                        "original_width": width,
                        "original_height": height,
                        "original_short_side": short_side,
                    }

                    if short_side < minimum_short_side:
                        rows.append(
                            {
                                **base_row,
                                "status": "excluded_short_side_lt_128",
                                "content_width": "",
                                "content_height": "",
                                "padding_left": "",
                                "padding_top": "",
                                "padding_right": "",
                                "padding_bottom": "",
                            }
                        )
                        continue

                    if width == height:
                        output_image = resize_square(image, size)
                        content_size = (size, size)
                        padding = (0, 0, 0, 0)
                        status = "resized_square"
                    else:
                        output_image, content_size, padding = resize_with_padding(
                            image,
                            size,
                            padding_color,
                        )
                        status = "resized_keep_ratio_padded"

                    save_image(output_image, destination)
                    rows.append(
                        {
                            **base_row,
                            "status": status,
                            "content_width": content_size[0],
                            "content_height": content_size[1],
                            "padding_left": padding[0],
                            "padding_top": padding[1],
                            "padding_right": padding[2],
                            "padding_bottom": padding[3],
                        }
                    )
            except (OSError, ValueError, UnidentifiedImageError) as error:
                raise RuntimeError(f"Cannot process image: {source}") from error

        staging_root.rename(output_root)
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise
    return rows


def write_manifest(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> int:
    args = build_parser().parse_args()
    rows = process_dataset(
        input_root=args.input_root,
        output_root=args.output_root,
        size=args.size,
        minimum_short_side=args.minimum_short_side,
        padding_color=args.padding_color,
    )
    write_manifest(args.manifest, rows)

    statuses = Counter(str(row["status"]) for row in rows)
    split_outputs = Counter(
        str(row["split"])
        for row in rows
        if not str(row["status"]).startswith("excluded")
    )
    print(f"Source images: {len(rows)}")
    for status, count in sorted(statuses.items()):
        print(f"  {status}: {count}")
    print("Output images by split:")
    for split, count in sorted(split_outputs.items()):
        print(f"  {split}: {count}")
    print(f"Output dataset: {args.output_root}")
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
