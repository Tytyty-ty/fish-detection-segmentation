from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

from constants import (
    DATASET_DOWNLOAD_USER_AGENT,
    DEFAULT_FISH_DATASET_DIR,
    DEFAULT_NEGATIVE_IMAGES_DIR,
    DEFAULT_PEIXOS_ARCHIVE,
    FISH_CLASS_ID,
    FISH_CLASS_NAME,
    PEIXOS_DATASET_URL,
    PEIXOS_FISH_CATEGORY_NAMES,
    PEIXOS_SOURCE_ROOT,
    PEIXOS_SPLITS,
)


def download_archive(archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = archive_path.with_suffix(archive_path.suffix + ".part")
    request = urllib.request.Request(
        PEIXOS_DATASET_URL, headers={"User-Agent": DATASET_DOWNLOAD_USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary_path.open("wb") as destination:
                while chunk := response.read(1024 * 1024):
                    destination.write(chunk)
        os.replace(temporary_path, archive_path)
    except (OSError, urllib.error.URLError):
        temporary_path.unlink(missing_ok=True)
        raise


def _polygon_area(points: list[float]) -> float:
    return abs(
        sum(
            points[index] * points[(index + 3) % len(points)]
            - points[index + 1] * points[(index + 2) % len(points)]
            for index in range(0, len(points), 2)
        )
    ) / 2


def _yolo_polygon(segmentation: Any, width: int, height: int) -> str | None:
    if not isinstance(segmentation, list):
        return None

    polygons = [
        polygon
        for polygon in segmentation
        if isinstance(polygon, list) and len(polygon) >= 6 and len(polygon) % 2 == 0
    ]
    if not polygons:
        return None

    polygon = max(polygons, key=_polygon_area)
    normalized: list[str] = []
    for index in range(0, len(polygon), 2):
        x = float(polygon[index]) / width
        y = float(polygon[index + 1]) / height
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        normalized.extend((f"{min(1.0, max(0.0, x)):.6f}", f"{min(1.0, max(0.0, y)):.6f}"))

    return f"{FISH_CLASS_ID} " + " ".join(normalized)


def convert_archive(
    archive_path: Path, output_root: Path, negative_dir: Path | None = None
) -> dict[str, int]:
    if (output_root / "data.yaml").exists():
        raise FileExistsError(
            f"Датасет уже подготовлен: {output_root}. "
            "Укажите другой путь через --output."
        )

    annotation_members: dict[str, tarfile.TarInfo] = {}
    image_members: dict[str, dict[str, tarfile.TarInfo]] = {
        split: {} for split in PEIXOS_SPLITS
    }

    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            try:
                root_index = parts.index(PEIXOS_SOURCE_ROOT)
            except ValueError:
                continue
            if len(parts) <= root_index + 2:
                continue

            source_split = parts[root_index + 1]
            if source_split not in PEIXOS_SPLITS:
                continue
            filename = PurePosixPath(parts[-1]).name
            if filename == "_annotations.coco.json":
                annotation_members[source_split] = member
            elif member.isfile() and PurePosixPath(filename).suffix.lower() in {
                ".jpg",
                ".jpeg",
                ".png",
            }:
                image_members[source_split][filename] = member

        if set(annotation_members) != set(PEIXOS_SPLITS):
            raise ValueError("В архиве отсутствуют COCO-аннотации train/valid/test.")

        output_root.mkdir(parents=True, exist_ok=True)
        totals = {"images": 0, "fish_instances": 0, "negative_images": 0}
        for source_split, target_split in PEIXOS_SPLITS.items():
            annotation_file = archive.extractfile(annotation_members[source_split])
            if annotation_file is None:
                raise ValueError(f"Не удалось прочитать аннотации: {source_split}")
            coco = json.load(annotation_file)
            fish_category_ids = {
                category["id"]
                for category in coco.get("categories", [])
                if category["name"].strip().lower() in PEIXOS_FISH_CATEGORY_NAMES
            }
            if not fish_category_ids:
                raise ValueError("В COCO-аннотациях не найдены категории рыб.")

            annotations_by_image: dict[int, list[dict[str, Any]]] = {}
            for annotation in coco.get("annotations", []):
                if annotation.get("category_id") in fish_category_ids:
                    annotations_by_image.setdefault(annotation["image_id"], []).append(
                        annotation
                    )

            image_dir = output_root / "images" / target_split
            label_dir = output_root / "labels" / target_split
            image_dir.mkdir(parents=True, exist_ok=True)
            label_dir.mkdir(parents=True, exist_ok=True)

            written_images = 0
            for image in coco.get("images", []):
                filename = PurePosixPath(image["file_name"]).name
                member = image_members[source_split].get(filename)
                if member is None:
                    raise ValueError(f"В архиве не найдено изображение {filename}.")
                image_file = archive.extractfile(member)
                if image_file is None:
                    raise ValueError(f"Не удалось прочитать изображение {filename}.")

                image_path = image_dir / filename
                image_path.write_bytes(image_file.read())
                lines = []
                width, height = int(image["width"]), int(image["height"])
                if width <= 0 or height <= 0:
                    raise ValueError(f"Некорректный размер изображения {filename}.")
                for annotation in annotations_by_image.get(image["id"], []):
                    line = _yolo_polygon(annotation.get("segmentation"), width, height)
                    if line is not None:
                        lines.append(line)
                (label_dir / f"{Path(filename).stem}.txt").write_text(
                    "\n".join(lines), encoding="utf-8"
                )
                written_images += 1
                totals["fish_instances"] += len(lines)

            if written_images == 0:
                raise ValueError(f"В split {source_split} нет изображений.")
            totals["images"] += written_images

        if negative_dir is not None and negative_dir.is_dir():
            image_extensions = {".jpg", ".jpeg", ".png"}
            negative_images = sorted(
                path
                for path in negative_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in image_extensions
            )
            train_image_dir = output_root / "images" / "train"
            train_label_dir = output_root / "labels" / "train"
            for index, source_path in enumerate(negative_images):
                filename = f"negative_{index:04d}_{source_path.name}"
                shutil.copyfile(source_path, train_image_dir / filename)
                (train_label_dir / f"{Path(filename).stem}.txt").write_text(
                    "", encoding="utf-8"
                )
            totals["images"] += len(negative_images)
            totals["negative_images"] = len(negative_images)

    dataset_path = output_root.resolve().as_posix().replace("'", "''")
    (output_root / "data.yaml").write_text(
        f"path: '{dataset_path}'\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        f"  {FISH_CLASS_ID}: {FISH_CLASS_NAME}\n",
        encoding="utf-8",
    )
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Скачивает и преобразует открытый COCO-датасет рыб в YOLO-seg."
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_PEIXOS_ARCHIVE,
        help="Путь к архиву; если файла нет, он будет загружен автоматически.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_FISH_DATASET_DIR,
        help="Каталог подготовленного YOLO-датасета.",
    )
    parser.add_argument(
        "--negative-dir",
        type=Path,
        default=DEFAULT_NEGATIVE_IMAGES_DIR,
        help="Каталог изображений без рыб, которые добавляются в train с пустой разметкой.",
    )
    args = parser.parse_args()

    if not args.archive.is_file():
        print(f"Загружаю датасет с Hugging Face: {PEIXOS_DATASET_URL}")
        download_archive(args.archive)

    totals = convert_archive(args.archive, args.output, args.negative_dir)
    print(
        f"Готово: {totals['images']} изображений, "
        f"{totals['fish_instances']} масок рыб, "
        f"{totals['negative_images']} фоновых изображений."
    )
    print(f"Конфигурация: {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()
