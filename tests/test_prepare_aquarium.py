from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate_aquarium import match_detections
from prepare_aquarium import read_yolo_boxes, sam_mask_to_polygon, select_aquarium_labels


class PrepareAquariumTests(unittest.TestCase):
    def test_selects_repeatable_fish_and_hard_negative_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            label_dir = Path(temporary_directory)
            for index in range(8):
                (label_dir / f"fish_{index}.txt").write_text(
                    "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                )
            for index in range(2):
                (label_dir / f"other_{index}.txt").write_text(
                    "1 0.5 0.5 0.2 0.2\n", encoding="utf-8"
                )
            (label_dir / "empty.txt").write_text("", encoding="utf-8")

            first = select_aquarium_labels(label_dir, count=10, seed=7)
            second = select_aquarium_labels(label_dir, count=10, seed=7)

            self.assertEqual(first, second)
            selected = {path.name for path in first}
            self.assertEqual(sum(name.startswith("fish_") for name in selected), 8)
            self.assertEqual(sum(name.startswith("other_") for name in selected), 2)
            self.assertNotIn("empty.txt", selected)

    def test_parses_sharks_and_rays_as_fish(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            label = Path(temporary_directory) / "sample.txt"
            label.write_text(
                "0 0.5 0.5 0.4 0.3\n4 0.3 0.3 0.2 0.2\n6 0.7 0.7 0.2 0.2\n",
                encoding="utf-8",
            )

            self.assertEqual(
                {box[0] for box in read_yolo_boxes(label)},
                {0, 4, 6},
            )

    def test_converts_binary_sam_mask_to_normalized_polygon(self) -> None:
        mask = np.zeros((80, 120), dtype=np.uint8)
        mask[20:60, 30:90] = 1

        polygon = sam_mask_to_polygon(mask)

        self.assertIsNotNone(polygon)
        assert polygon is not None
        values = [float(value) for value in polygon.split()[1:]]
        self.assertEqual(polygon.split()[0], "0")
        self.assertGreaterEqual(len(values), 6)
        self.assertEqual(len(values) % 2, 0)
        self.assertTrue(all(0 <= value <= 1 for value in values))


class EvaluateAquariumTests(unittest.TestCase):
    def test_matches_each_ground_truth_once(self) -> None:
        predictions = [
            (0.0, 0.0, 10.0, 10.0, 0.9),
            (0.0, 0.0, 10.0, 10.0, 0.8),
            (20.0, 20.0, 30.0, 30.0, 0.7),
        ]
        ground_truth = [(0.0, 0.0, 10.0, 10.0)]

        self.assertEqual(match_detections(predictions, ground_truth), (1, 2, 0))


if __name__ == "__main__":
    unittest.main()
