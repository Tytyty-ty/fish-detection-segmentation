from __future__ import annotations

import argparse
import csv
import math
import random
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download
from ultralytics import SAM

from constants import (
    AQUARIUM_DATASET_ID,
    AQUARIUM_DATASET_URL,
    AQUARIUM_FISH_CLASS_IDS,
    AQUARIUM_LICENSE,
    AQUARIUM_NON_FISH_CLASS_IDS,
    AQUARIUM_TRAIN_REPEATS,
    DEFAULT_AQUARIUM_DATASET_DIR,
    DEFAULT_AQUARIUM_IMAGE_COUNT,
    DEFAULT_CPU_DEVICE,
    DEFAULT_FISH_DATASET_DIR,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_RANDOM_SEED,
    FISH_CLASS_ID,
    FISH_CLASS_NAME,
    SAM_WEIGHTS_FILENAME,
)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
YoloBox = tuple[int, float, float, float, float]
Detection = tuple[float, float, float, float, float]


def read_yolo_boxes(label_path: Path) -> list[YoloBox]:
    boxes: list[YoloBox] = []
    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{label_path}:{line_number}: ожидалось 5 значений.")
        class_id = int(values[0])
        cx, cy, width, height = (float(value) for value in values[1:])
        if class_id not in AQUARIUM_FISH_CLASS_IDS | AQUARIUM_NON_FISH_CLASS_IDS:
            raise ValueError(f"{label_path}:{line_number}: неизвестный класс {class_id}.")
        if not all(math.isfinite(value) for value in (cx, cy, width, height)):
            raise ValueError(f"{label_path}:{line_number}: координаты должны быть конечными.")
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{label_path}:{line_number}: координаты вне диапазона [0, 1].")
        boxes.append((class_id, cx, cy, width, height))
    return boxes


def select_aquarium_labels(
    label_dir: Path,
    count: int = DEFAULT_AQUARIUM_IMAGE_COUNT,
    seed: int = DEFAULT_RANDOM_SEED,
) -> list[Path]:
    if count < 1:
        raise ValueError("Количество изображений должно быть положительным.")

    positive: list[Path] = []
    negative: list[Path] = []
    for label_path in sorted(label_dir.glob("*.txt")):
        classes = {box[0] for box in read_yolo_boxes(label_path)}
        if classes & AQUARIUM_FISH_CLASS_IDS:
            positive.append(label_path)
        elif classes & AQUARIUM_NON_FISH_CLASS_IDS:
            negative.append(label_path)

    positive_count = round(count * 0.8)
    negative_count = count - positive_count
    if len(positive) < positive_count or len(negative) < negative_count:
        raise ValueError(
            f"Для выборки {count} нужны {positive_count} кадров с рыбами и "
            f"{negative_count} кадров без рыб; найдено {len(positive)} и {len(negative)}."
        )

    rng = random.Random(seed)
    rng.shuffle(positive)
    rng.shuffle(negative)
    selected = positive[:positive_count] + negative[:negative_count]
    rng.shuffle(selected)
    return selected


def sam_mask_to_polygon(mask: np.ndarray) -> str | None:
    if mask.ndim != 2:
        raise ValueError("Ожидалась двумерная маска.")
    height, width = mask.shape
    binary = (mask > 0.5).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 4:
        return None
    perimeter = cv2.arcLength(contour, closed=True)
    polygon = cv2.approxPolyDP(contour, max(1.0, perimeter * 0.003), closed=True)
    if len(polygon) < 3:
        return None

    normalized: list[str] = []
    for point in polygon.reshape(-1, 2):
        x = min(1.0, max(0.0, float(point[0]) / max(width - 1, 1)))
        y = min(1.0, max(0.0, float(point[1]) / max(height - 1, 1)))
        normalized.extend((f"{x:.6f}", f"{y:.6f}"))
    return f"{FISH_CLASS_ID} " + " ".join(normalized)


def match_detections(
    predictions: Iterable[Detection],
    ground_truth: Iterable[tuple[float, float, float, float]],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[int, int, int]:
    predicted = sorted(predictions, key=lambda detection: detection[4], reverse=True)
    targets = list(ground_truth)
    matched: set[int] = set()
    true_positives = 0

    for prediction in predicted:
        best_index = -1
        best_iou = 0.0
        for index, target in enumerate(targets):
            if index in matched:
                continue
            x1 = max(prediction[0], target[0])
            y1 = max(prediction[1], target[1])
            x2 = min(prediction[2], target[2])
            y2 = min(prediction[3], target[3])
            intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            pred_area = max(0.0, prediction[2] - prediction[0]) * max(
                0.0, prediction[3] - prediction[1]
            )
            target_area = max(0.0, target[2] - target[0]) * max(
                0.0, target[3] - target[1]
            )
            union = pred_area + target_area - intersection
            iou = intersection / union if union else 0.0
            if iou > best_iou:
                best_index, best_iou = index, iou
        if best_index >= 0 and best_iou >= iou_threshold:
            matched.add(best_index)
            true_positives += 1

    false_positives = len(predicted) - true_positives
    false_negatives = len(targets) - true_positives
    return true_positives, false_positives, false_negatives


def _find_local_image(image_dir: Path, stem: str) -> Path:
    for suffix in IMAGE_SUFFIXES:
        candidate = image_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Для разметки не найдено изображение {stem} в {image_dir}.")


def _copy_base_split(base_data: Path, stage: Path, split: str) -> int:
    source_images = base_data / "images" / split
    source_labels = base_data / "labels" / split
    target_images = stage / "images" / split
    target_labels = stage / "labels" / split
    target_images.mkdir(parents=True, exist_ok=True)
    target_labels.mkdir(parents=True, exist_ok=True)

    copied = 0
    for label_path in sorted(source_labels.glob("*.txt")):
        if split == "train" and label_path.name.startswith("fishvista_"):
            continue
        image_path = _find_local_image(source_images, label_path.stem)
        shutil.copyfile(image_path, target_images / image_path.name)
        shutil.copyfile(label_path, target_labels / label_path.name)
        copied += 1
    if copied == 0:
        raise ValueError(f"В базовом split {split} нет размеченных изображений.")
    return copied


def _write_sam_labels(
    image_path: Path,
    source_label: Path,
    destination: Path,
    sam: SAM,
    device: str,
) -> int:
    boxes = read_yolo_boxes(source_label)
    fish_boxes = [box for box in boxes if box[0] in AQUARIUM_FISH_CLASS_IDS]
    if not fish_boxes:
        destination.write_text("", encoding="utf-8")
        return 0

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Не удалось прочитать изображение {image_path}.")
    height, width = image.shape[:2]
    prompts = [
        [
            max(0.0, (cx - box_width / 2) * width),
            max(0.0, (cy - box_height / 2) * height),
            min(float(width), (cx + box_width / 2) * width),
            min(float(height), (cy + box_height / 2) * height),
        ]
        for _, cx, cy, box_width, box_height in fish_boxes
    ]
    result = sam.predict(
        str(image_path), bboxes=prompts, device=device, verbose=False
    )[0]
    if result.masks is None:
        raise ValueError(f"SAM не вернул маски для рыб в {image_path.name}.")
    masks = result.masks.data.cpu().numpy()
    if len(masks) != len(fish_boxes):
        raise ValueError(
            f"SAM вернул {len(masks)} масок для {len(fish_boxes)} рыб "
            f"в {image_path.name}."
        )

    polygons = [sam_mask_to_polygon(mask) for mask in masks]
    if any(polygon is None for polygon in polygons):
        raise ValueError(f"SAM вернул пустую/вырожденную маску в {image_path.name}.")
    destination.write_text(
        "\n".join(polygon for polygon in polygons if polygon is not None),
        encoding="utf-8",
    )
    return len(polygons)


def prepare_aquarium(
    base_data: Path,
    output: Path,
    count: int = DEFAULT_AQUARIUM_IMAGE_COUNT,
    seed: int = DEFAULT_RANDOM_SEED,
    sam_weights: str = SAM_WEIGHTS_FILENAME,
    device: str = DEFAULT_CPU_DEVICE,
) -> dict[str, int]:
    if not (base_data / "data.yaml").is_file():
        raise FileNotFoundError(f"Сначала подготовьте базовый датасет: {base_data}.")
    if not 100 <= count <= 150:
        raise ValueError("Количество изображений должно быть от 100 до 150.")
    if output.exists():
        raise FileExistsError(f"Каталог уже существует: {output}. Укажите новый --output.")
    output.parent.mkdir(parents=True, exist_ok=True)

    cache_root = Path(
        snapshot_download(
            repo_id=AQUARIUM_DATASET_ID,
            repo_type="dataset",
            allow_patterns=(
                "train/labels/*",
                "valid/labels/*",
                "README.dataset.txt",
            ),
        )
    )
    selected_train = select_aquarium_labels(cache_root / "train" / "labels", count, seed)
    valid_labels = sorted((cache_root / "valid" / "labels").glob("*.txt"))
    if not valid_labels:
        raise FileNotFoundError("В Aquarium Qlnqy нет размётки validation.")
    source_samples = [("train", label) for label in selected_train]
    source_samples.extend(("valid", label) for label in valid_labels)

    downloaded: dict[tuple[str, str], Path] = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(
                hf_hub_download,
                repo_id=AQUARIUM_DATASET_ID,
                repo_type="dataset",
                filename=f"{split}/images/{label.stem}.jpg",
            ): (split, label.stem)
            for split, label in source_samples
        }
        for future in as_completed(futures):
            downloaded[futures[future]] = Path(future.result())

    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}-", dir=output.parent
    ) as temporary_directory:
        stage = Path(temporary_directory)
        base_train = _copy_base_split(base_data, stage, "train")
        base_test = _copy_base_split(base_data, stage, "test")
        for split in ("train", "val", "test"):
            (stage / "images" / split).mkdir(parents=True, exist_ok=True)
            (stage / "labels" / split).mkdir(parents=True, exist_ok=True)

        attribution_path = stage / "aquarium_attributions.csv"
        attribution_fields = (
            "local_filename",
            "source_filename",
            "source_split",
            "license",
            "source_dataset",
            "source_url",
            "fish_boxes",
            "sam_checkpoint",
            "training_copies",
        )
        attribution_rows: list[dict[str, str | int]] = []
        totals = {"added_train": 0, "added_val": 0, "fish_instances": 0}
        sam = SAM(sam_weights)

        for sample_number, (source_split, label_path) in enumerate(
            source_samples, start=1
        ):
            source_image = downloaded[(source_split, label_path.stem)]
            local_stem = f"aquarium_{source_split}_{label_path.stem}"
            repeats = AQUARIUM_TRAIN_REPEATS if source_split == "train" else 1
            split = "train" if source_split == "train" else "val"
            local_name = f"{local_stem}_r1.jpg"
            image_path = stage / "images" / split / local_name
            label_out = stage / "labels" / split / f"{Path(local_name).stem}.txt"
            shutil.copyfile(source_image, image_path)
            mask_count = _write_sam_labels(
                image_path, label_path, label_out, sam, device
            )
            totals["fish_instances"] += mask_count

            for repeat in range(2, repeats + 1):
                repeated_name = f"{local_stem}_r{repeat}.jpg"
                shutil.copyfile(image_path, stage / "images" / split / repeated_name)
                shutil.copyfile(
                    label_out,
                    stage / "labels" / split / f"{Path(repeated_name).stem}.txt",
                )

            if split == "train":
                totals["added_train"] += repeats
            else:
                totals["added_val"] += 1
            attribution_rows.append(
                {
                    "local_filename": local_name,
                    "source_filename": label_path.name,
                    "source_split": source_split,
                    "license": AQUARIUM_LICENSE,
                    "source_dataset": AQUARIUM_DATASET_ID,
                    "source_url": AQUARIUM_DATASET_URL,
                    "fish_boxes": mask_count,
                    "sam_checkpoint": sam_weights,
                    "training_copies": repeats,
                }
            )
            if sample_number % 10 == 0 or sample_number == len(source_samples):
                print(
                    f"Создание SAM-масок: {sample_number}/{len(source_samples)}.",
                    flush=True,
                )

        with attribution_path.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=attribution_fields)
            writer.writeheader()
            writer.writerows(attribution_rows)

        license_source = cache_root / "README.dataset.txt"
        shutil.copyfile(license_source, stage / "AQUARIUM_SOURCE_README.txt")
        dataset_path = output.resolve().as_posix().replace("'", "''")
        (stage / "data.yaml").write_text(
            f"path: '{dataset_path}'\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            f"  {FISH_CLASS_ID}: {FISH_CLASS_NAME}\n",
            encoding="utf-8",
        )
        stage.replace(output)

    return {
        **totals,
        "unique_train_images": count,
        "base_train_images": base_train,
        "base_test_images": base_test,
        "validation_images": len(valid_labels),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Добавляет 100–150 Aquarium Qlnqy изображений; SAM строит "
            "псевдомаски по лицензированным рамочным аннотациям."
        )
    )
    parser.add_argument("--base-data", type=Path, default=DEFAULT_FISH_DATASET_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_AQUARIUM_DATASET_DIR)
    parser.add_argument("--count", type=int, default=DEFAULT_AQUARIUM_IMAGE_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--sam-weights", default=SAM_WEIGHTS_FILENAME)
    parser.add_argument("--device", default=DEFAULT_CPU_DEVICE)
    args = parser.parse_args()

    totals = prepare_aquarium(
        args.base_data,
        args.output,
        args.count,
        args.seed,
        args.sam_weights,
        args.device,
    )
    print(
        f"Aquarium Qlnqy: {totals['unique_train_images']} уникальных train-фото "
        f"({totals['added_train']} записей с повторным семплированием), "
        f"{totals['added_val']} validation-фото; "
        f"сформировано {totals['fish_instances']} псевдомасок."
    )
    print(
        f"В чистый датасет перенесено {totals['base_train_images']} базовых train "
        f"и {totals['base_test_images']} исходных test изображений."
    )
    print(f"Данные: {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()
