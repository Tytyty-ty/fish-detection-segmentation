from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

from constants import (
    DEFAULT_AQUARIUM_DATASET_DIR,
    DEFAULT_CPU_DEVICE,
    DEFAULT_LOCAL_EXAMPLE_REPEATS,
    DEFAULT_LOCAL_EXAMPLES_SOURCE_DIR,
    DEFAULT_LOCAL_NEGATIVE_REPEATS,
    DEFAULT_SAM_WEIGHTS_PATH,
)
from prepare_aquarium import sam_mask_to_polygon


EXAMPLE_NAMES = ("fish1", "fish2", "fish3")
EXAMPLE_BOXES: dict[str, tuple[tuple[int, int, int, int], ...]] = {
    "fish3": (
        (390, 0, 525, 50),
        (515, 20, 700, 160),
        (105, 180, 320, 320),
        (290, 175, 410, 290),
        (405, 130, 480, 260),
        (640, 225, 740, 345),
        (260, 350, 490, 480),
        (245, 440, 325, 490),
    ),
}
Point = tuple[int, int]
PointPrompt = tuple[tuple[Point, ...], tuple[int, ...]]
EXAMPLE_POINT_PROMPTS: dict[str, tuple[PointPrompt, ...]] = {
    "fish1": (
        (
            (
                (245, 270),
                (140, 300),
                (245, 410),
                (335, 330),
                (20, 200),
                (445, 330),
                (430, 580),
                (20, 570),
            ),
            (1, 1, 1, 1, 0, 0, 0, 0),
        ),
    ),
    "fish2": (
        (((110, 60), (200, 135)), (1, 0)),
        (((330, 70), (430, 140)), (1, 0)),
        (((95, 220), (215, 280)), (1, 0)),
        (((330, 205), (230, 280)), (1, 0)),
        (((70, 360), (10, 430)), (1, 0)),
        (((170, 365), (210, 315)), (1, 0)),
        (((330, 370), (230, 315)), (1, 0)),
    ),
}


def _read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV не смог прочитать изображение: {path}")
    return image


def validate_crop(
    crop: tuple[int, int, int, int], width: int, height: int, name: str
) -> None:
    x1, y1, x2, y2 = crop
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"Некорректная область {crop} для кадра {name}.")


def _validate_boxes(
    boxes: tuple[tuple[int, int, int, int], ...], width: int, height: int, name: str
) -> None:
    for box in boxes:
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Некорректная рамка {box} для изображения {name}.")


def _validate_points(
    prompts: tuple[PointPrompt, ...],
    width: int,
    height: int,
    name: str,
) -> None:
    for points, labels in prompts:
        if len(points) != len(labels) or not points:
            raise ValueError(f"Некорректные точки/метки для изображения {name}.")
        if any(label not in (0, 1) for label in labels) or 1 not in labels:
            raise ValueError(f"Некорректные метки SAM для изображения {name}.")
        for x, y in points:
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"Некорректная точка {(x, y)} для изображения {name}.")


def merge_nearby_mask_regions(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("Ожидалась двумерная SAM-маска.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Размер ядра должен быть положительным нечётным числом.")
    binary = (mask > 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def _labels_from_masks(masks: np.ndarray | None, expected_count: int, name: str) -> str:
    if masks is None or len(masks) != expected_count:
        actual_count = 0 if masks is None else len(masks)
        raise ValueError(
            f"SAM вернул {actual_count} масок вместо {expected_count} для {name}."
        )

    polygons = [sam_mask_to_polygon(mask) for mask in masks]
    if any(polygon is None for polygon in polygons):
        raise ValueError(f"SAM вернул пустую/вырожденную маску для {name}.")
    return "\n".join(polygon for polygon in polygons if polygon is not None)


def _add_negative_example(
    source: Path,
    image_directory: Path,
    label_directory: Path,
    repeats: int,
) -> int:
    if not source.is_file():
        raise FileNotFoundError(f"Не найден негативный пример: {source}")
    if repeats < 1:
        raise ValueError("Число повторов негативного примера должно быть положительным.")

    for repeat in range(1, repeats + 1):
        stem = f"user_negative_{source.stem}_r{repeat:02d}"
        shutil.copyfile(source, image_directory / f"{stem}{source.suffix.lower()}")
        (label_directory / f"{stem}.txt").write_text("", encoding="utf-8")
    return repeats


def add_local_examples(
    dataset: Path,
    source_directory: Path,
    sam_weights: Path,
    device: str,
    repeats: int,
    negative_source: Path | None = None,
    negative_repeats: int = DEFAULT_LOCAL_NEGATIVE_REPEATS,
) -> int:
    image_directory = dataset / "images" / "train"
    label_directory = dataset / "labels" / "train"
    if not (dataset / "data.yaml").is_file():
        raise FileNotFoundError(
            f"Не найден конфиг YOLO-датасета: {dataset / 'data.yaml'}"
        )
    if not image_directory.is_dir() or not label_directory.is_dir():
        raise FileNotFoundError(
            f"В датасете нет каталогов images/train и labels/train: {dataset}"
        )
    if not sam_weights.is_file():
        raise FileNotFoundError(f"Не найдены веса SAM: {sam_weights}")
    if repeats < 1:
        raise ValueError("Число повторов должно быть положительным.")
    if negative_source is not None:
        if not negative_source.is_file():
            raise FileNotFoundError(f"Не найден негативный пример: {negative_source}")
        if negative_repeats < 1:
            raise ValueError(
                "Число повторов негативного примера должно быть положительным."
            )

    sources = {name: source_directory / f"{name}.jpg" for name in EXAMPLE_NAMES}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(f"Не найдено контрольное изображение: {path}")

    model = SAM(str(sam_weights))
    for name, source in sources.items():
        image = _read_image(source)
        height, width = image.shape[:2]
        if name in EXAMPLE_BOXES:
            prompts = EXAMPLE_BOXES[name]
            _validate_boxes(prompts, width, height, name)
            result = model.predict(
                source=image,
                bboxes=[list(box) for box in prompts],
                device=device,
                verbose=False,
            )[0]
        else:
            prompts = EXAMPLE_POINT_PROMPTS[name]
            _validate_points(prompts, width, height, name)
            result = model.predict(
                source=image,
                points=[
                    [list(point) for point in points]
                    for points, _ in prompts
                ],
                labels=[list(labels) for _, labels in prompts],
                device=device,
                verbose=False,
            )[0]
        masks = None if result.masks is None else result.masks.data.cpu().numpy()
        if name == "fish1" and masks is not None:
            masks = np.stack(
                [merge_nearby_mask_regions(mask, kernel_size=17) for mask in masks]
            )
        label_text = _labels_from_masks(masks, len(prompts), name)

        for repeat in range(1, repeats + 1):
            stem = f"user_example_{name}_r{repeat:02d}"
            shutil.copyfile(source, image_directory / f"{stem}.jpg")
            (label_directory / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    negative_count = 0
    if negative_source is not None:
        negative_count = _add_negative_example(
            negative_source, image_directory, label_directory, negative_repeats
        )
    return len(EXAMPLE_NAMES) * repeats + negative_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Добавляет пользовательские изображения рыб в train с SAM-масками."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_AQUARIUM_DATASET_DIR)
    parser.add_argument("--source", type=Path, default=DEFAULT_LOCAL_EXAMPLES_SOURCE_DIR)
    parser.add_argument("--sam-weights", type=Path, default=DEFAULT_SAM_WEIGHTS_PATH)
    parser.add_argument("--device", default=DEFAULT_CPU_DEVICE)
    parser.add_argument("--repeats", type=int, default=DEFAULT_LOCAL_EXAMPLE_REPEATS)
    parser.add_argument(
        "--negative-source",
        type=Path,
        help="Изображение без рыб для добавления в train с пустой разметкой.",
    )
    parser.add_argument(
        "--negative-repeats", type=int, default=DEFAULT_LOCAL_NEGATIVE_REPEATS
    )
    args = parser.parse_args()

    count = add_local_examples(
        args.dataset,
        args.source,
        args.sam_weights,
        args.device,
        args.repeats,
        args.negative_source,
        args.negative_repeats,
    )
    print(f"Добавлено в train пользовательских изображений: {count}.")


if __name__ == "__main__":
    main()
