from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from detect import run_stream


class _FakeResult:
    def __init__(self, frame: np.ndarray) -> None:
        self.frame = frame

    def plot(self) -> np.ndarray:
        return self.frame


class _FakeModel:
    def predict(self, source: np.ndarray, **kwargs) -> list[_FakeResult]:
        _ = kwargs
        return [_FakeResult(source)]


class DetectStreamTests(unittest.TestCase):
    def test_reads_and_writes_video_under_unicode_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            video_directory = Path(temporary_directory) / "рыба"
            video_directory.mkdir()
            source = video_directory / "вход.mp4"
            output = video_directory / "результат.mp4"
            writer = cv2.VideoWriter(
                str(source),
                cv2.VideoWriter_fourcc(*"mp4v"),
                5.0,
                (64, 48),
            )
            self.assertTrue(writer.isOpened())
            for value in range(5):
                writer.write(np.full((48, 64, 3), value * 30, dtype=np.uint8))
            writer.release()

            run_stream(_FakeModel(), str(source), output, 0.25, 64, show=False)

            capture = cv2.VideoCapture(str(output))
            self.assertTrue(capture.isOpened())
            success, frame = capture.read()
            capture.release()
            self.assertTrue(success)
            self.assertEqual(frame.shape[:2], (48, 64))


if __name__ == "__main__":
    unittest.main()
