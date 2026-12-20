from __future__ import annotations

import unittest

import cv2
import numpy as np

from prepare_fishvista import _licensed_rows, fish_silhouette_polygon


class PrepareFishVistaTests(unittest.TestCase):
    def test_selects_only_reusable_licenses(self) -> None:
        rows = [
            {"filename": "a.jpg", "license": "CC0"},
            {"filename": "b.jpg", "license": "CC BY 4.0"},
            {"filename": "c.jpg", "license": "CC BY-NC-ND"},
        ]

        selected = _licensed_rows(rows, count=2, seed=42)

        self.assertEqual({row["filename"] for row in selected}, {"a.jpg", "b.jpg"})

    def test_extracts_a_fish_polygon_from_white_background(self) -> None:
        image = np.full((100, 160, 3), 255, dtype=np.uint8)
        cv2.ellipse(image, (80, 50), (52, 22), 0, 0, 360, (50, 90, 130), -1)
        cv2.fillConvexPoly(
            image,
            np.array([[28, 50], [10, 34], [10, 66]], dtype=np.int32),
            (50, 90, 130),
        )

        polygon = fish_silhouette_polygon(image)

        self.assertIsNotNone(polygon)
        assert polygon is not None
        values = [float(value) for value in polygon.split()[1:]]
        self.assertGreaterEqual(len(values), 6)
        self.assertEqual(len(values) % 2, 0)
        self.assertTrue(all(0 <= value <= 1 for value in values))

    def test_rejects_an_image_without_foreground(self) -> None:
        image = np.full((64, 64, 3), 255, dtype=np.uint8)

        self.assertIsNone(fish_silhouette_polygon(image))


if __name__ == "__main__":
    unittest.main()
