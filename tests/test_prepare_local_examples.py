from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from prepare_local_examples import (
    _add_negative_example,
    _labels_from_masks,
    merge_nearby_mask_regions,
    _validate_boxes,
    _validate_points,
    validate_crop,
)


class PrepareLocalExamplesTests(unittest.TestCase):
    def test_validates_boxes_against_image_dimensions(self) -> None:
        _validate_boxes(
            ((0, 0, 20, 10), (5, 2, 19, 9)), width=20, height=10, name="fish"
        )

        with self.assertRaises(ValueError):
            _validate_boxes(((0, 0, 21, 10),), width=20, height=10, name="fish")

    def test_validates_point_prompts_against_image_dimensions(self) -> None:
        _validate_points(
            ((((2, 3), (18, 8)), (1, 0)),),
            width=20,
            height=10,
            name="fish",
        )

        with self.assertRaises(ValueError):
            _validate_points(
                ((((2, 3), (20, 8)), (1, 0)),),
                width=20,
                height=10,
                name="fish",
            )

    def test_rejects_point_prompts_with_mismatched_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "точки/метки"):
            _validate_points(
                ((((2, 3), (18, 8)), (1,)),),
                width=20,
                height=10,
                name="fish",
            )

    def test_rejects_missing_sam_masks(self) -> None:
        with self.assertRaisesRegex(ValueError, "вместо 1"):
            _labels_from_masks(None, expected_count=1, name="fish1")

    def test_adds_negative_copies_with_empty_yolo_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "no_fish.jpg"
            source.write_bytes(b"image")
            images = root / "images"
            labels = root / "labels"
            images.mkdir()
            labels.mkdir()

            count = _add_negative_example(source, images, labels, repeats=2)

            self.assertEqual(count, 2)
            self.assertTrue((images / "user_negative_no_fish_r01.jpg").is_file())
            self.assertEqual(
                (labels / "user_negative_no_fish_r01.txt").read_text(
                    encoding="utf-8"
                ),
                "",
            )

    def test_converts_each_sam_mask_to_a_yolo_instance(self) -> None:
        masks = np.zeros((2, 40, 60), dtype=np.uint8)
        masks[0, 5:20, 6:30] = 1
        masks[1, 21:35, 32:55] = 1

        labels = _labels_from_masks(masks, expected_count=2, name="fish")

        self.assertEqual(len(labels.splitlines()), 2)
        self.assertTrue(all(line.startswith("0 ") for line in labels.splitlines()))

    def test_merges_nearby_disconnected_sam_regions(self) -> None:
        mask = np.zeros((30, 30), dtype=np.uint8)
        mask[5:15, 5:12] = 1
        mask[5:15, 15:22] = 1

        merged = merge_nearby_mask_regions(mask, kernel_size=5)

        count, _ = cv2.connectedComponents(merged)
        self.assertEqual(count, 2)

    def test_validates_webcam_crops_against_frame_dimensions(self) -> None:
        validate_crop((0, 0, 20, 10), width=20, height=10, name="webcam")

        with self.assertRaises(ValueError):
            validate_crop((0, 0, 21, 10), width=20, height=10, name="webcam")


if __name__ == "__main__":
    unittest.main()
