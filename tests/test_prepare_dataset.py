from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from prepare_dataset import convert_archive


class PrepareDatasetTests(unittest.TestCase):
    def test_converts_fish_polygons_and_ignores_non_fish_classes(self) -> None:
        coco = {
            "categories": [
                {"id": 0, "name": "peixos"},
                {"id": 1, "name": "peix"},
                {"id": 2, "name": "taca"},
            ],
            "images": [
                {"id": 1, "file_name": "sample.jpg", "width": 100, "height": 50}
            ],
            "annotations": [
                {
                    "image_id": 1,
                    "category_id": 1,
                    "segmentation": [[10, 5, 50, 5, 50, 25, 10, 25]],
                },
                {
                    "image_id": 1,
                    "category_id": 2,
                    "segmentation": [[60, 5, 80, 5, 80, 20, 60, 20]],
                },
            ],
        }
        source_image = b"sample-image"

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            archive_path = temporary_path / "source.tar.gz"
            output_path = temporary_path / "yolo"
            negative_directory = temporary_path / "negative"
            negative_directory.mkdir()
            (negative_directory / "no_fish.jpg").write_bytes(source_image)
            with tarfile.open(archive_path, "w:gz") as archive:
                for split in ("train", "valid", "test"):
                    annotation_data = json.dumps(coco).encode("utf-8")
                    annotation_info = tarfile.TarInfo(
                        f"prefix/peixos-fish/{split}/_annotations.coco.json"
                    )
                    annotation_info.size = len(annotation_data)
                    archive.addfile(annotation_info, io.BytesIO(annotation_data))

                    image_info = tarfile.TarInfo(
                        f"prefix/peixos-fish/{split}/sample.jpg"
                    )
                    image_info.size = len(source_image)
                    archive.addfile(image_info, io.BytesIO(source_image))

            totals = convert_archive(archive_path, output_path, negative_directory)

            label_path = output_path / "labels" / "train" / "sample.txt"
            self.assertEqual(
                totals,
                {"images": 4, "fish_instances": 3, "negative_images": 1},
            )
            self.assertEqual(
                label_path.read_text(encoding="utf-8"),
                "0 0.100000 0.100000 0.500000 0.100000 "
                "0.500000 0.500000 0.100000 0.500000",
            )
            self.assertEqual(
                (output_path / "images" / "val" / "sample.jpg").read_bytes(),
                source_image,
            )
            self.assertEqual(
                (output_path / "labels" / "train" / "negative_0000_no_fish.txt").read_text(
                    encoding="utf-8"
                ),
                "",
            )
            config = (output_path / "data.yaml").read_text(encoding="utf-8")
            self.assertIn(f"path: '{output_path.resolve().as_posix()}'", config)
            self.assertIn("0: fish", config)


if __name__ == "__main__":
    unittest.main()
