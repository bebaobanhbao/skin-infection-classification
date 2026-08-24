#!/usr/bin/env python3
"""Sao chép ảnh bị gắn cờ chất lượng kém sang một dataset riêng.

Ảnh nguồn không bị sửa, di chuyển hoặc xóa. Cấu trúc tương đối
``<split>/<disease>/<filename>`` được giữ nguyên trong thư mục đích.
"""

from __future__ import annotations

import argparse
import csv
import filecmp
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {
    "image_path",
    "split",
    "disease",
    "quality_status",
    "flags",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Copy review-status images into a separate dataset tree."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=PROJECT_ROOT
        / "data"
        / "metadata"
        / "image_quality_per_image.csv",
        help="CSV produced by scripts/export_image_quality_csv.py.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "images",
        help="Root directory containing train/val/test.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "anhkemchatluong",
        help="Output dataset; source split/class paths are preserved.",
    )
    parser.add_argument(
        "--status",
        default="review",
        help="Only copy CSV rows with this quality_status.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite a destination file when its content differs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print counts without copying files.",
    )
    return parser


def read_selected_rows(csv_path: Path, status: str) -> List[Dict[str, str]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Quality CSV does not exist: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"Quality CSV is missing columns: {missing}")
        rows = [row for row in reader if row["quality_status"] == status]
    if not rows:
        raise ValueError(f"No CSV rows have quality_status={status!r}")
    return rows


def source_relative_path(source: Path, data_root: Path) -> Path:
    """Trả đường dẫn dưới data root và từ chối path traversal."""

    resolved_source = source.resolve()
    resolved_root = data_root.resolve()
    try:
        relative = resolved_source.relative_to(resolved_root)
    except ValueError as error:
        raise ValueError(
            f"Source is outside the configured dataset: {resolved_source}"
        ) from error
    if len(relative.parts) != 3:
        raise ValueError(
            "Expected source layout <split>/<disease>/<filename>, "
            f"got: {relative}"
        )
    return relative


def copy_selected_images(
    rows: Iterable[Dict[str, str]],
    data_root: Path,
    output_root: Path,
    overwrite: bool = False,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Copy selected rows with ``shutil.copy2`` and return operation counts."""

    output_root = output_root.resolve()
    data_root = data_root.resolve()
    if output_root == data_root:
        raise ValueError("output_root must be different from data_root")

    counts: Counter = Counter()
    split_counts: Counter = Counter()
    disease_counts: Counter = Counter()
    flag_counts: Counter = Counter()
    seen_destinations = set()

    for row in rows:
        raw_path = Path(row["image_path"])
        source = raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path
        if not source.is_file():
            raise FileNotFoundError(f"Source image does not exist: {source}")

        relative = source_relative_path(source, data_root)
        split, disease, _ = relative.parts
        if split != row["split"] or disease != row["disease"]:
            raise ValueError(
                f"CSV labels do not match source path: {row['image_path']}"
            )

        destination = output_root / relative
        if destination in seen_destinations:
            raise ValueError(f"Duplicate destination in CSV: {destination}")
        seen_destinations.add(destination)

        split_counts[split] += 1
        disease_counts[disease] += 1
        flag_counts.update(flag for flag in row["flags"].split("|") if flag)

        if dry_run:
            counts["would_copy"] += 1
            continue

        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if filecmp.cmp(source, destination, shallow=False):
                counts["skipped_identical"] += 1
                continue
            if not overwrite:
                raise FileExistsError(
                    f"Destination differs; use --overwrite to replace: {destination}"
                )
            counts["overwritten"] += 1
        else:
            counts["copied"] += 1
        shutil.copy2(source, destination)

    return {
        "operation_counts": dict(sorted(counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "disease_counts": dict(sorted(disease_counts.items())),
        "flag_counts": dict(sorted(flag_counts.items())),
        "selected_images": len(seen_destinations),
    }


def main() -> int:
    args = build_parser().parse_args()
    rows = read_selected_rows(args.csv, args.status)
    result = copy_selected_images(
        rows=rows,
        data_root=args.data_root,
        output_root=args.output_root,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    print(f"Selected images: {result['selected_images']}")
    for operation, count in result["operation_counts"].items():
        print(f"  {operation}: {count}")
    print("By split:")
    for split, count in result["split_counts"].items():
        print(f"  {split}: {count}")
    print(f"Output: {args.output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
