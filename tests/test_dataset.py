"""Test pipeline dữ liệu Phase 1 bằng cả ảnh thật và ảnh tổng hợp."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import WeightedRandomSampler

from src.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    DISEASE_CLASSES,
    PROJECT_ROOT,
    SkinDiseaseDataset,
    TransformConfig,
    build_datasets,
    build_transform,
    build_weighted_sampler,
    compute_class_weights,
    create_dataloader,
)
from src.image_quality import QualityThresholds, inspect_image
import yaml


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_root = PROJECT_ROOT / "data" / "images"
        cls.datasets = build_datasets(cls.data_root)
        with (PROJECT_ROOT / "data" / "metadata" / "dataset_summary.json").open(
            encoding="utf-8"
        ) as file:
            cls.summary = json.load(file)

    def test_lengths_and_class_counts_match_phase0_metadata(self):
        for split, dataset in self.datasets.items():
            expected = self.summary["distribution"]["splits"][split]
            self.assertEqual(expected["total"], len(dataset))
            self.assertEqual(expected["disease_counts"], dataset.class_counts)

    def test_multitask_sample_shape_and_labels(self):
        image, agent_label, disease_label = self.datasets["val"][0]
        self.assertEqual((3, 224, 224), tuple(image.shape))
        self.assertEqual(torch.float32, image.dtype)
        self.assertTrue(torch.isfinite(image).all())
        self.assertIn(agent_label, range(4))
        self.assertIn(disease_label, range(12))

    def test_eval_transform_is_deterministic(self):
        first = self.datasets["val"][0][0]
        second = self.datasets["val"][0][0]
        self.assertTrue(torch.equal(first, second))

    def test_single_task_can_return_path(self):
        dataset = SkinDiseaseDataset(
            self.data_root,
            "test",
            transform=build_transform("test"),
            return_agent=False,
            return_path=True,
        )
        image, disease_label, path = dataset[0]
        self.assertEqual((3, 224, 224), tuple(image.shape))
        self.assertIn(disease_label, range(12))
        self.assertTrue(Path(path).is_file())

    def test_class_weights_follow_documented_formula(self):
        dataset = self.datasets["train"]
        weights = compute_class_weights(dataset.targets)
        counts = torch.bincount(
            torch.tensor(dataset.targets), minlength=len(DISEASE_CLASSES)
        )
        expected_mass = len(dataset) / len(DISEASE_CLASSES)
        actual_mass = weights * counts
        self.assertTrue(
            torch.allclose(
                actual_mass,
                torch.full_like(actual_mass, expected_mass),
                atol=1e-4,
            )
        )

    def test_weighted_sampler_and_dataloader(self):
        dataset = self.datasets["train"]
        sampler = build_weighted_sampler(dataset.targets, seed=7)
        self.assertIsInstance(sampler, WeightedRandomSampler)
        self.assertEqual(len(dataset), len(sampler))

        loader = create_dataloader(
            dataset,
            batch_size=4,
            num_workers=0,
            use_weighted_sampler=True,
            seed=7,
        )
        images, agent_labels, disease_labels = next(iter(loader))
        self.assertEqual((4, 3, 224, 224), tuple(images.shape))
        self.assertEqual((4,), tuple(agent_labels.shape))
        self.assertEqual((4,), tuple(disease_labels.shape))

    def test_validation_loader_rejects_shuffle(self):
        with self.assertRaises(ValueError):
            create_dataloader(self.datasets["val"], shuffle=True)

    def test_yaml_transform_config_is_valid(self):
        with (PROJECT_ROOT / "configs" / "data.yaml").open(encoding="utf-8") as file:
            config = yaml.safe_load(file)
        transform_config = TransformConfig.from_mapping(config["transform"])
        self.assertEqual(224, transform_config.image_size)
        self.assertEqual((0.8, 1.0), transform_config.crop_scale)

    def test_normalization_constants_match_imagenet(self):
        self.assertEqual((0.485, 0.456, 0.406), IMAGENET_MEAN)
        self.assertEqual((0.229, 0.224, 0.225), IMAGENET_STD)


class ImageQualityTest(unittest.TestCase):
    def test_dark_low_resolution_synthetic_image_is_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dark.png"
            Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(path)
            result = inspect_image(path, QualityThresholds())
        self.assertIn("low_resolution", result["reasons"])
        self.assertIn("very_dark", result["reasons"])
        self.assertIn("low_contrast", result["reasons"])
        self.assertIn("possibly_blurry", result["reasons"])


if __name__ == "__main__":
    unittest.main()
