"""Check HaGRID label adaptation, subject metadata and annotated crops offline."""

import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from deeplearning.data import create_dataloaders
from deeplearning.download_dataset import CLASS_MAPPING, crop_hand, download_image, select_images
import test_data_pipeline


class HaGRIDTests(unittest.TestCase):
    def test_download_resume_validates_cached_pixels(self):
        content = io.BytesIO()
        Image.new("RGB", (80, 100), "red").save(content, format="JPEG")
        item = {"image_id": "sample", "url": "https://example.test/image.jpg",
                "class": "fist", "bbox_xywh": [0.2, 0.2, 0.4, 0.4]}
        with tempfile.TemporaryDirectory() as temporary, \
             patch("deeplearning.download_dataset.fetch", return_value=content.getvalue()) as fetch:
            cache = Path(temporary)
            first = download_image(item, cache)
            self.assertEqual(first, download_image(item, cache))
            fetch.assert_called_once()
            # A readable but changed cache image must not reuse stale metadata.
            Image.new("RGB", (256, 256), "blue").save(cache / "sample.png")
            self.assertEqual(first, download_image(item, cache))
            self.assertEqual(fetch.call_count, 2)
            self.assertFalse((cache / "sample.part").exists())

    def test_selection_uses_official_subject_split(self):
        rows, annotations = [], {}
        for label in CLASS_MAPPING:
            for split in ("train", "val", "test"):
                for index in range(20):
                    image_id = f"{label}-{split}-{index}"
                    # Deliberately disagree with the mirror's split.
                    rows.append({"image_path": f"data/train/{label}/{image_id}.jpg", "label": label, "split": "train"})
                    annotations[image_id] = {"subject_id": f"{split}-{index}", "split": split,
                                              "labels": [label], "bboxes": [[0.2, 0.2, 0.3, 0.4]]}
        selected = select_images(rows, annotations, per_class=20, seed=42)
        self.assertEqual(len(selected), 120)
        self.assertEqual(selected, select_images(rows, annotations, per_class=20, seed=42))
        for label in CLASS_MAPPING.values():
            self.assertEqual([sum(item["class"] == label and item["split"] == split for item in selected)
                              for split in ("train", "val", "test")], [14, 3, 3])
        for item in selected:
            self.assertTrue(item["subject_id"].startswith(item["split"]))
        annotations["like-test-0"]["subject_id"] = "train-0"
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            select_images(rows, annotations, per_class=20, seed=42)

    def test_crop_keeps_annotated_hand_with_context(self):
        image = Image.new("RGB", (100, 80), "blue")
        image.paste("red", (40, 20, 60, 60))
        crop = crop_hand(image, [0.4, 0.25, 0.2, 0.5])
        self.assertEqual(crop.size, (256, 256))
        self.assertEqual(crop.getpixel((128, 128)), (255, 0, 0))
        self.assertEqual(crop.getpixel((0, 0)), (0, 0, 255))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            crop_hand(image, [0.9, 0.9, 0.5, 0.5])

    def test_loaders_reject_subject_leakage_and_changed_images(self):
        # Reuse only the fixture; do not duplicate the original test suite.
        fixture = test_data_pipeline.DataPipelineTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        from deeplearning.dataset import split_dataset

        output = fixture.root / "processed"
        manifest = split_dataset(fixture.raw, output)
        for record in manifest["samples"]:
            record["subject_id"] = record["split"]
        path = output / "manifest.json"
        path.write_text(json.dumps(manifest))
        create_dataloaders(output)
        manifest["samples"][0]["subject_id"] = "test"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "subject spans"):
            create_dataloaders(output)
        manifest["samples"][0]["subject_id"] = manifest["samples"][0]["split"]
        manifest["samples"][0]["sha256_rgb"] = "incorrect"
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "missing or stale"):
            create_dataloaders(output)
