from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from detect import _read_image, _write_image


class DetectIOTests(unittest.TestCase):
    def test_reads_and_writes_images_under_unicode_paths(self) -> None:
        image = np.full((16, 20, 3), 127, dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(success)

        with tempfile.TemporaryDirectory() as temporary_directory:
            image_directory = Path(temporary_directory) / "рыба"
            image_directory.mkdir()
            source = image_directory / "изображение.jpg"
            output = image_directory / "результат.jpg"
            encoded.tofile(source)

            decoded = _read_image(source)
            _write_image(output, decoded)

            self.assertEqual(decoded.shape, image.shape)
            self.assertEqual(_read_image(output).shape, image.shape)


if __name__ == "__main__":
    unittest.main()
