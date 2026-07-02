"""Dataset, transform, sampler và DataLoader cho Phase 1.

Pipeline mặc định đọc bộ ảnh 224x224 tại ``outputs/resize``. Các transform chỉ
chạy trong bộ nhớ; không ghi đè ảnh. Thứ tự nhãn được đọc từ metadata Phase 0.
"""

from __future__ import annotations

import random
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "outputs" / "resize"
LABEL_MAPPING_PATH = PROJECT_ROOT / "data" / "metadata" / "label_mapping.json"
VALID_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_ALIASES = {"train": "train", "val": "val", "validation": "val", "test": "test"}


def _load_label_mapping(path: Path = LABEL_MAPPING_PATH) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Phase 0 label mapping: {path}. "
            "Generate data/metadata/label_mapping.json before Phase 1."
        )
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    required = {
        "disease_classes",
        "agent_classes",
        "disease_to_idx",
        "agent_to_idx",
        "disease_to_agent",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(f"Label mapping is missing keys: {missing}")
    if set(payload["disease_classes"]) != set(payload["disease_to_idx"]):
        raise ValueError("disease_classes and disease_to_idx are inconsistent")
    if set(payload["disease_classes"]) != set(payload["disease_to_agent"]):
        raise ValueError("disease_classes and disease_to_agent are inconsistent")
    return payload


_LABEL_MAPPING = _load_label_mapping()
DISEASE_CLASSES = tuple(_LABEL_MAPPING["disease_classes"])
AGENT_CLASSES = tuple(_LABEL_MAPPING["agent_classes"])
DISEASE_TO_IDX = {
    name: int(index) for name, index in _LABEL_MAPPING["disease_to_idx"].items()
}
AGENT_TO_IDX = {
    name: int(index) for name, index in _LABEL_MAPPING["agent_to_idx"].items()
}
DISEASE_TO_AGENT = dict(_LABEL_MAPPING["disease_to_agent"])


@dataclass(frozen=True)
class TransformConfig:
    """Các phép làm giàu ảnh bảo thủ, phù hợp dữ liệu tổn thương da."""

    image_size: int = 224
    eval_resize: int = 256
    input_already_resized: bool = True
    crop_scale: Tuple[float, float] = (0.8, 1.0)
    crop_ratio: Tuple[float, float] = (0.9, 1.1)
    horizontal_flip_probability: float = 0.5
    rotation_probability: float = 0.5
    rotation_degrees: float = 10.0
    color_jitter_brightness: float = 0.1
    color_jitter_contrast: float = 0.1
    color_jitter_saturation: float = 0.1
    color_jitter_hue: float = 0.02

    def __post_init__(self) -> None:
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")
        if not self.input_already_resized and self.eval_resize < self.image_size:
            raise ValueError("eval_resize must be >= image_size")
        if not (0 < self.crop_scale[0] <= self.crop_scale[1] <= 1):
            raise ValueError("crop_scale must satisfy 0 < min <= max <= 1")
        if not (0 < self.crop_ratio[0] <= self.crop_ratio[1]):
            raise ValueError("crop_ratio values must be positive and ordered")
        if not 0 <= self.horizontal_flip_probability <= 1:
            raise ValueError("horizontal_flip_probability must be in [0, 1]")
        if not 0 <= self.rotation_probability <= 1:
            raise ValueError("rotation_probability must be in [0, 1]")
        if not 0 <= self.rotation_degrees <= 30:
            raise ValueError("rotation_degrees must be in [0, 30]")
        jitter_values = (
            self.color_jitter_brightness,
            self.color_jitter_contrast,
            self.color_jitter_saturation,
            self.color_jitter_hue,
        )
        if any(value < 0 for value in jitter_values):
            raise ValueError("Color jitter values cannot be negative")
        if self.color_jitter_hue > 0.5:
            raise ValueError("color_jitter_hue cannot exceed 0.5")

    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]]) -> "TransformConfig":
        parameters = dict(values or {})
        for key in ("crop_scale", "crop_ratio"):
            if key in parameters:
                parameters[key] = tuple(parameters[key])
        return cls(**parameters)


@dataclass(frozen=True)
class ImageSample:
    path: Path
    disease_name: str
    disease_label: int
    agent_label: int


def build_transform(
    split: str,
    config: Optional[TransformConfig] = None,
) -> transforms.Compose:
    """Tạo transform ngẫu nhiên cho train và xác định cho val/test."""

    normalized_split = SPLIT_ALIASES.get(split.lower())
    if normalized_split is None:
        raise ValueError(f"Unknown split: {split!r}")
    config = config or TransformConfig()

    if normalized_split == "train":
        # Fill theo mean ImageNet giúp góc sinh ra bởi phép xoay ít tạo viền đen
        # giả hơn. Jitter giữ nhẹ để không làm sai màu sắc lâm sàng.
        rotation_fill = tuple(round(channel * 255) for channel in IMAGENET_MEAN)
        operations = [
            transforms.RandomResizedCrop(
                config.image_size,
                scale=config.crop_scale,
                ratio=config.crop_ratio,
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.RandomHorizontalFlip(config.horizontal_flip_probability),
            transforms.RandomApply(
                [
                    transforms.RandomRotation(
                        config.rotation_degrees,
                        interpolation=InterpolationMode.BILINEAR,
                        fill=rotation_fill,
                    )
                ],
                p=config.rotation_probability,
            ),
            transforms.ColorJitter(
                brightness=config.color_jitter_brightness,
                contrast=config.color_jitter_contrast,
                saturation=config.color_jitter_saturation,
                hue=config.color_jitter_hue,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    elif config.input_already_resized:
        # outputs/resize đã là RGB 224x224. Không resize lần hai để tránh mất
        # thêm chi tiết do nội suy và không crop phần tổn thương/padding.
        operations = [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    else:
        operations = [
            transforms.Resize(
                config.eval_resize,
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            transforms.CenterCrop(config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    return transforms.Compose(operations)


class SkinDiseaseDataset(Dataset):
    """Dataset phân loại bệnh da với nhãn bệnh và nhóm tác nhân.

    Mặc định mỗi mẫu là ``(image, agent_label, disease_label)``. Với baseline
    single-task, đặt ``return_agent=False`` để nhận ``(image, disease_label)``.
    Nếu cần debug, ``return_path=True`` nối thêm đường dẫn chuỗi ở cuối tuple.
    """

    def __init__(
        self,
        data_root: Optional[Union[str, Path]] = None,
        split: str = "train",
        transform: Optional[Any] = None,
        return_agent: bool = True,
        return_path: bool = False,
        strict: bool = True,
    ) -> None:
        normalized_split = SPLIT_ALIASES.get(split.lower())
        if normalized_split is None:
            raise ValueError(f"Unknown split: {split!r}")

        self.data_root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
        self.split = normalized_split
        self.split_root = self.data_root / normalized_split
        self.transform = transform or build_transform(normalized_split)
        self.return_agent = return_agent
        self.return_path = return_path
        self.strict = strict
        self.samples = self._discover_samples()
        self.targets = [sample.disease_label for sample in self.samples]
        self.agent_targets = [sample.agent_label for sample in self.samples]

    def _discover_samples(self) -> List[ImageSample]:
        if not self.split_root.is_dir():
            raise FileNotFoundError(f"Split directory does not exist: {self.split_root}")

        expected_classes = set(DISEASE_CLASSES)
        actual_classes = {
            path.name for path in self.split_root.iterdir() if path.is_dir()
        }
        missing = sorted(expected_classes - actual_classes)
        extra = sorted(actual_classes - expected_classes)
        if self.strict and (missing or extra):
            raise ValueError(
                f"Class directories do not match mapping for {self.split}: "
                f"missing={missing}, extra={extra}"
            )

        samples: List[ImageSample] = []
        empty_classes = []
        for disease_name in DISEASE_CLASSES:
            class_root = self.split_root / disease_name
            if not class_root.is_dir():
                continue
            paths = sorted(
                path
                for path in class_root.iterdir()
                if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS
            )
            if not paths:
                empty_classes.append(disease_name)
                continue
            disease_label = DISEASE_TO_IDX[disease_name]
            agent_label = AGENT_TO_IDX[DISEASE_TO_AGENT[disease_name]]
            samples.extend(
                ImageSample(
                    path=path,
                    disease_name=disease_name,
                    disease_label=disease_label,
                    agent_label=agent_label,
                )
                for path in paths
            )

        if self.strict and empty_classes:
            raise ValueError(f"Empty classes in {self.split}: {empty_classes}")
        if not samples:
            raise ValueError(f"No supported images found in {self.split_root}")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        try:
            with Image.open(sample.path) as image:
                image = image.convert("RGB")
                image_tensor = self.transform(image)
        except (OSError, ValueError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Cannot load image: {sample.path}") from error

        if self.return_agent:
            result = (image_tensor, sample.agent_label, sample.disease_label)
        else:
            result = (image_tensor, sample.disease_label)
        if self.return_path:
            result = (*result, str(sample.path))
        return result

    @property
    def class_counts(self) -> Dict[str, int]:
        label_counts = Counter(self.targets)
        return {
            disease: label_counts[DISEASE_TO_IDX[disease]]
            for disease in DISEASE_CLASSES
        }


def compute_class_weights(
    targets: Sequence[int],
    num_classes: int = len(DISEASE_CLASSES),
) -> torch.Tensor:
    """Tính ``N / (C * n_c)`` để dùng với weighted cross-entropy."""

    if not targets:
        raise ValueError("targets cannot be empty")
    target_tensor = torch.as_tensor(targets, dtype=torch.long)
    if target_tensor.min().item() < 0 or target_tensor.max().item() >= num_classes:
        raise ValueError("targets contain a class index outside num_classes")
    counts = torch.bincount(target_tensor, minlength=num_classes).to(torch.float64)
    if torch.any(counts == 0):
        missing = torch.where(counts == 0)[0].tolist()
        raise ValueError(f"Cannot compute weights; missing classes: {missing}")
    weights = len(targets) / (num_classes * counts)
    return weights.to(torch.float32)


def build_weighted_sampler(
    targets: Sequence[int],
    num_classes: int = len(DISEASE_CLASSES),
    seed: int = 42,
    replacement: bool = True,
) -> WeightedRandomSampler:
    """Tạo sampler có trọng số nghịch đảo tần suất của lớp."""

    class_weights = compute_class_weights(targets, num_classes).to(torch.float64)
    target_tensor = torch.as_tensor(targets, dtype=torch.long)
    sample_weights = class_weights[target_tensor]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(targets),
        replacement=replacement,
        generator=generator,
    )


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    dataset: SkinDiseaseDataset,
    batch_size: int = 32,
    num_workers: int = 0,
    use_weighted_sampler: bool = False,
    shuffle: Optional[bool] = None,
    pin_memory: Optional[bool] = None,
    drop_last: bool = False,
    seed: int = 42,
) -> DataLoader:
    """Tạo DataLoader tái lập được; sampler và shuffle loại trừ lẫn nhau."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    if use_weighted_sampler and dataset.split != "train":
        raise ValueError("Weighted sampler is only allowed for the train split")

    sampler = None
    if use_weighted_sampler:
        sampler = build_weighted_sampler(dataset.targets, seed=seed)
        if shuffle is True:
            raise ValueError("shuffle=True cannot be combined with a sampler")
        effective_shuffle = False
    else:
        effective_shuffle = dataset.split == "train" if shuffle is None else shuffle
        if dataset.split != "train" and effective_shuffle:
            raise ValueError("Validation and test DataLoaders must not shuffle")

    generator = torch.Generator()
    generator.manual_seed(seed)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=effective_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator,
        persistent_workers=num_workers > 0,
    )


def build_datasets(
    data_root: Optional[Union[str, Path]] = None,
    transform_config: Optional[TransformConfig] = None,
    return_agent: bool = True,
    return_path: bool = False,
) -> Dict[str, SkinDiseaseDataset]:
    """Tạo đồng thời train/val/test với transform đúng cho từng split."""

    config = transform_config or TransformConfig()
    return {
        split: SkinDiseaseDataset(
            data_root=data_root or DEFAULT_DATA_ROOT,
            split=split,
            transform=build_transform(split, config),
            return_agent=return_agent,
            return_path=return_path,
        )
        for split in ("train", "val", "test")
    }
