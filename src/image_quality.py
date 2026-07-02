"""Đánh giá chất lượng ảnh không phá dữ liệu cho Phase 1.

Các ngưỡng chỉ tạo danh sách ứng viên cần xem thủ công. Module này không xóa,
di chuyển hoặc ghi đè bất kỳ ảnh nào.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image
import yaml

from src.dataset import (
    DISEASE_CLASSES,
    DISEASE_TO_AGENT,
    PROJECT_ROOT,
    VALID_IMAGE_EXTENSIONS,
)


SPLITS = ("train", "val", "test")
QUALITY_REASONS = (
    "low_resolution",
    "extreme_aspect_ratio",
    "very_dark",
    "very_bright",
    "low_contrast",
    "possibly_blurry",
)
QUALITY_CSV_FIELDS = (
    "image_path",
    "split",
    "disease",
    "agent",
    "filename",
    "extension",
    "width",
    "height",
    "mode",
    "brightness",
    "contrast",
    "sharpness",
    "aspect_ratio",
    *QUALITY_REASONS,
    "quality_status",
    "flags",
)


def _read_config(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return payload


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _discover_images(
    data_root: Path,
) -> tuple[Dict[str, Dict[str, List[Path]]], List[str], List[str]]:
    images: Dict[str, Dict[str, List[Path]]] = {}
    errors: List[str] = []
    ignored: List[str] = []
    expected_classes = set(DISEASE_CLASSES)

    for split in SPLITS:
        split_root = data_root / split
        if not split_root.is_dir():
            errors.append(f"Missing split directory: {split_root}")
            images[split] = {}
            continue
        actual_classes = {path.name for path in split_root.iterdir() if path.is_dir()}
        if actual_classes != expected_classes:
            errors.append(
                f"{split}: class mismatch; "
                f"missing={sorted(expected_classes - actual_classes)}, "
                f"extra={sorted(actual_classes - expected_classes)}"
            )
        images[split] = {}
        for disease in DISEASE_CLASSES:
            class_root = split_root / disease
            paths = []
            if class_root.is_dir():
                for path in sorted(class_root.iterdir()):
                    if not path.is_file():
                        continue
                    if path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                        paths.append(path)
                    else:
                        ignored.append(
                            path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
                        )
            images[split][disease] = paths
    return images, errors, ignored


@dataclass(frozen=True)
class QualityThresholds:
    """Ngưỡng bảo thủ để gắn cờ, không phải tiêu chuẩn tự động loại ảnh."""

    minimum_width: int = 224
    minimum_height: int = 224
    maximum_aspect_ratio: float = 4.0
    dark_brightness: float = 25.0
    bright_brightness: float = 235.0
    minimum_contrast: float = 10.0
    minimum_sharpness: float = 20.0
    analysis_size: int = 256

    def __post_init__(self) -> None:
        if self.minimum_width <= 0 or self.minimum_height <= 0:
            raise ValueError("Minimum dimensions must be positive")
        if self.maximum_aspect_ratio < 1:
            raise ValueError("maximum_aspect_ratio must be >= 1")
        if not 0 <= self.dark_brightness < self.bright_brightness <= 255:
            raise ValueError("Brightness thresholds must satisfy 0 <= dark < bright <= 255")
        if self.minimum_contrast < 0 or self.minimum_sharpness < 0:
            raise ValueError("Contrast and sharpness thresholds cannot be negative")
        if self.analysis_size < 32:
            raise ValueError("analysis_size must be >= 32")

    @classmethod
    def from_mapping(
        cls, values: Optional[Mapping[str, Any]]
    ) -> "QualityThresholds":
        return cls(**dict(values or {}))


def _percentiles(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"min": None, "p05": None, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(array.min()), 4),
        "p05": round(float(np.percentile(array, 5)), 4),
        "median": round(float(np.median(array)), 4),
        "p95": round(float(np.percentile(array, 95)), 4),
        "max": round(float(array.max()), 4),
    }


def _sharpness_score(gray: np.ndarray) -> float:
    """Variance of a discrete Laplacian; higher generally means sharper."""

    if min(gray.shape) < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    laplacian = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * center
    )
    return float(np.var(laplacian))


def inspect_image(path: Path, thresholds: QualityThresholds) -> Dict[str, Any]:
    """Đo các chỉ số đơn giản trên thumbnail RGB của một ảnh."""

    with Image.open(path) as image:
        original_mode = image.mode
        width, height = image.size
        image = image.convert("RGB")
        image.thumbnail(
            (thresholds.analysis_size, thresholds.analysis_size),
            Image.Resampling.BILINEAR,
        )
        gray = np.asarray(image.convert("L"), dtype=np.float32)

    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = _sharpness_score(gray)
    aspect_ratio = max(width / height, height / width)

    reasons = []
    if width < thresholds.minimum_width or height < thresholds.minimum_height:
        reasons.append("low_resolution")
    if aspect_ratio > thresholds.maximum_aspect_ratio:
        reasons.append("extreme_aspect_ratio")
    if brightness < thresholds.dark_brightness:
        reasons.append("very_dark")
    if brightness > thresholds.bright_brightness:
        reasons.append("very_bright")
    if contrast < thresholds.minimum_contrast:
        reasons.append("low_contrast")
    if sharpness < thresholds.minimum_sharpness:
        reasons.append("possibly_blurry")

    return {
        "width": width,
        "height": height,
        "mode": original_mode,
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "sharpness": round(sharpness, 4),
        "aspect_ratio": round(aspect_ratio, 4),
        "reasons": reasons,
    }


def quality_csv_row(
    path: Path,
    split: str,
    disease: str,
    metrics: Mapping[str, Any],
) -> Dict[str, Any]:
    """Chuyển metric của một ảnh thành một dòng CSV có schema cố định."""

    reasons = set(metrics["reasons"])
    row = {
        "image_path": path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "split": split,
        "disease": disease,
        "agent": DISEASE_TO_AGENT[disease],
        "filename": path.name,
        "extension": path.suffix.lower(),
        "width": metrics["width"],
        "height": metrics["height"],
        "mode": metrics["mode"],
        "brightness": metrics["brightness"],
        "contrast": metrics["contrast"],
        "sharpness": metrics["sharpness"],
        "aspect_ratio": metrics["aspect_ratio"],
        "quality_status": "review" if reasons else "pass",
        "flags": "|".join(sorted(reasons)),
    }
    row.update({reason: int(reason in reasons) for reason in QUALITY_REASONS})
    return row


def export_image_quality_csv(
    data_root: Path,
    output_path: Path,
    thresholds: Optional[QualityThresholds] = None,
) -> Dict[str, Any]:
    """Xuất một dòng chất lượng cho mỗi ảnh mà không thay đổi dataset."""

    thresholds = thresholds or QualityThresholds()
    images, structure_errors, ignored = _discover_images(data_root)
    if structure_errors:
        raise ValueError("; ".join(structure_errors))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    status_counts: Counter = Counter()
    reason_counts: Counter = Counter()
    total = 0
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=QUALITY_CSV_FIELDS)
            writer.writeheader()
            for split in SPLITS:
                for disease in DISEASE_CLASSES:
                    for path in images[split][disease]:
                        metrics = inspect_image(path, thresholds)
                        row = quality_csv_row(path, split, disease, metrics)
                        writer.writerow(row)
                        total += 1
                        status_counts[row["quality_status"]] += 1
                        reason_counts.update(metrics["reasons"])
        os.replace(temporary_name, output_path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise

    return {
        "output_path": str(output_path),
        "total_images": total,
        "status_counts": dict(sorted(status_counts.items())),
        "reason_counts": dict(sorted(reason_counts.items())),
        "ignored_non_image_files": ignored,
    }


def analyze_image_quality(
    data_root: Path,
    thresholds: Optional[QualityThresholds] = None,
) -> Dict[str, Any]:
    """Quét toàn bộ dataset và trả report các ảnh nên xem lại thủ công."""

    thresholds = thresholds or QualityThresholds()
    images, structure_errors, ignored = _discover_images(data_root)
    if structure_errors:
        raise ValueError("; ".join(structure_errors))

    candidates: List[Dict[str, Any]] = []
    reason_counts: Counter = Counter()
    mode_counts: Counter = Counter()
    format_counts: Counter = Counter()
    split_candidate_counts: Counter = Counter()
    disease_candidate_counts: Counter = Counter()
    brightness_values: List[float] = []
    contrast_values: List[float] = []
    sharpness_values: List[float] = []
    aspect_values: List[float] = []
    widths: List[float] = []
    heights: List[float] = []
    total = 0

    for split in SPLITS:
        for disease in DISEASE_CLASSES:
            for path in images[split][disease]:
                total += 1
                metrics = inspect_image(path, thresholds)
                mode_counts[metrics["mode"]] += 1
                format_counts[path.suffix.lower()] += 1
                brightness_values.append(metrics["brightness"])
                contrast_values.append(metrics["contrast"])
                sharpness_values.append(metrics["sharpness"])
                aspect_values.append(metrics["aspect_ratio"])
                widths.append(metrics["width"])
                heights.append(metrics["height"])
                if metrics["reasons"]:
                    reason_counts.update(metrics["reasons"])
                    split_candidate_counts[split] += 1
                    disease_candidate_counts[disease] += 1
                    candidates.append(
                        {
                            "path": path.resolve().relative_to(
                                PROJECT_ROOT.resolve()
                            ).as_posix(),
                            "split": split,
                            "disease": disease,
                            **metrics,
                        }
                    )

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "non_destructive": True,
        "note": (
            "Candidates are heuristic flags for manual review; "
            "do not delete images automatically from this report."
        ),
        "data_root": data_root.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix(),
        "thresholds": asdict(thresholds),
        "total_images": total,
        "candidate_images": len(candidates),
        "candidate_rate": round(len(candidates) / total, 6) if total else 0.0,
        "reason_counts": dict(sorted(reason_counts.items())),
        "candidate_counts_by_split": {
            split: split_candidate_counts[split] for split in SPLITS
        },
        "candidate_counts_by_disease": {
            disease: disease_candidate_counts[disease]
            for disease in DISEASE_CLASSES
        },
        "dataset_statistics": {
            "width": _percentiles(widths),
            "height": _percentiles(heights),
            "aspect_ratio": _percentiles(aspect_values),
            "brightness": _percentiles(brightness_values),
            "contrast": _percentiles(contrast_values),
            "sharpness": _percentiles(sharpness_values),
            "mode_counts": dict(sorted(mode_counts.items())),
            "format_counts": dict(sorted(format_counts.items())),
        },
        "ignored_non_image_files": ignored,
        "candidates": candidates,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a non-destructive image quality report."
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
        default=PROJECT_ROOT / "data" / "metadata" / "image_quality_report.json",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = _read_config(args.config) if args.config.is_file() else {}
    thresholds = QualityThresholds.from_mapping(config.get("quality"))
    report = analyze_image_quality(args.data_root, thresholds)
    _write_json(args.output, report)
    print(f"Images analyzed: {report['total_images']}")
    print(
        "Candidates for manual review: "
        f"{report['candidate_images']} ({report['candidate_rate']:.2%})"
    )
    for reason, count in report["reason_counts"].items():
        print(f"  {reason}: {count}")
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
