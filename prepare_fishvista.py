from __future__ import annotations

import argparse
import csv
import hashlib
import random
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from constants import (
    DATASET_DOWNLOAD_USER_AGENT,
    DEFAULT_FISH_DATASET_DIR,
    DEFAULT_FISHVISTA_IMAGE_COUNT,
    DEFAULT_RANDOM_SEED,
    FISH_CLASS_ID,
    FISHVISTA_ALLOWED_LICENSES,
    FISHVISTA_DATASET_ROOT,
    FISHVISTA_METADATA_URL,
)

def _read_metadata() -> list[dict[str, str]]:
    request = urllib.request.Request(
        FISHVISTA_METADATA_URL, headers={"User-Agent": DATASET_DOWNLOAD_USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        text = response.read().decode("utf-8-sig")
    return list(csv.DictReader(text.splitlines()))


def _licensed_rows(rows: list[dict[str, str]], count: int, seed: int) -> list[dict[str, str]]:
    eligible = [
        row
        for row in rows
        if row.get("license", "").strip() in FISHVISTA_ALLOWED_LICENSES
        and row.get("filename", "").strip()
    ]
    unique_rows = {row["filename"]: row for row in eligible}
    eligible = list(unique_rows.values())
    random.Random(seed).shuffle(eligible)
    if count > len(eligible):
        raise ValueError(
            f"Запрошено {count} изображений, но с разрешёнными лицензиями "
            f"найдено только {len(eligible)}."
        )
    return eligible[:count]


def fish_silhouette_polygon(image: np.ndarray) -> str | None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Ожидалось цветное изображение с тремя каналами.")
    height, width = image.shape[:2]
    if width < 2 or height < 2:
        return None

    foreground = (np.min(image, axis=2) < 245).astype(np.uint8)
    foreground = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        np.ones((3, 3), dtype=np.uint8),
    )
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground, connectivity=8
    )
    if component_count <= 1:
        return None

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest_area = int(stats[largest_label, cv2.CC_STAT_AREA])
    image_area = width * height
    if largest_area < image_area * 0.01 or largest_area > image_area * 0.95:
        return None

    mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, closed=True)
    polygon = cv2.approxPolyDP(contour, 0.002 * perimeter, closed=True)
    if len(polygon) < 3:
        return None

    normalized: list[str] = []
    for point in polygon.reshape(-1, 2):
        x = min(1.0, max(0.0, float(point[0]) / width))
        y = min(1.0, max(0.0, float(point[1]) / height))
        normalized.extend((f"{x:.6f}", f"{y:.6f}"))
    return f"{FISH_CLASS_ID} " + " ".join(normalized)


def _download_image(filename: str) -> bytes:
    encoded_name = urllib.parse.quote(filename, safe="")
    for shard in range(1, 8):
        url = f"{FISHVISTA_DATASET_ROOT}/Images/chunk_{shard}/{encoded_name}"
        request = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": DATASET_DOWNLOAD_USER_AGENT},
        )
        try:
            with urllib.request.urlopen(request, timeout=30):
                image_request = urllib.request.Request(
                    url, headers={"User-Agent": DATASET_DOWNLOAD_USER_AGENT}
                )
                with urllib.request.urlopen(image_request, timeout=60) as response:
                    return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                continue
            raise
    raise FileNotFoundError(
        f"Не найдено изображение Fish-Vista ни в одном из семи фрагментов: {filename}"
    )


def append_fishvista(
    data_root: Path,
    count: int = DEFAULT_FISHVISTA_IMAGE_COUNT,
    seed: int = DEFAULT_RANDOM_SEED,
) -> dict[str, int]:
    train_images = data_root / "images" / "train"
    train_labels = data_root / "labels" / "train"
    if not (data_root / "data.yaml").is_file() or not train_images.is_dir():
        raise FileNotFoundError(
            f"Сначала подготовьте основной датасет командой "
            f"python prepare_dataset.py (ожидается {data_root / 'data.yaml'})."
        )
    if count < 1:
        raise ValueError("Количество изображений должно быть положительным.")

    rows = _licensed_rows(_read_metadata(), count, seed)
    attribution_path = data_root / "fishvista_attributions.csv"
    existing_names: set[str] = set()
    if attribution_path.is_file():
        with attribution_path.open("r", encoding="utf-8", newline="") as source:
            existing_names = {
                row["local_filename"] for row in csv.DictReader(source)
            }

    added = 0
    skipped = 0
    attribution_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        downloads = [executor.submit(_download_image, row["filename"]) for row in rows]
        for row, future in zip(rows, downloads, strict=True):
            image_bytes = future.result()
            image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Не удалось декодировать изображение {row['filename']}.")
            polygon = fish_silhouette_polygon(image)
            if polygon is None:
                skipped += 1
                print(f"Пропущено: не удалось выделить силуэт {row['filename']}")
                continue

            filename_hash = hashlib.sha1(
                row["filename"].encode("utf-8")
            ).hexdigest()[:12]
            local_filename = f"fishvista_{filename_hash}.jpg"
            if local_filename in existing_names:
                continue

            image_path = train_images / local_filename
            image_path.write_bytes(image_bytes)
            (train_labels / f"{Path(local_filename).stem}.txt").write_text(
                polygon, encoding="utf-8"
            )
            attribution_rows.append(
                {
                    "local_filename": local_filename,
                    "source_filename": row["filename"],
                    "license": row.get("license", "").strip(),
                    "source": row.get("source", "").strip(),
                    "owner": row.get("owner", "").strip(),
                    "original_url": row.get("original_url", "").strip(),
                    "dataset": "Fish-Vista",
                }
            )
            existing_names.add(local_filename)
            added += 1

    if attribution_rows:
        write_header = not attribution_path.exists()
        with attribution_path.open("a", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(
                destination,
                fieldnames=(
                    "local_filename",
                    "source_filename",
                    "license",
                    "source",
                    "owner",
                    "original_url",
                    "dataset",
                ),
            )
            if write_header:
                writer.writeheader()
            writer.writerows(attribution_rows)

    return {"added": added, "skipped": skipped, "requested": count}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Добавляет лицензированные изображения Fish-Vista в train; "
            "силуэты извлекаются из белого фона."
        )
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_FISH_DATASET_DIR)
    parser.add_argument("--count", type=int, default=DEFAULT_FISHVISTA_IMAGE_COUNT)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args()

    totals = append_fishvista(args.data, args.count, args.seed)
    print(
        f"Fish-Vista: добавлено {totals['added']}, "
        f"пропущено из-за некачественного силуэта {totals['skipped']}."
    )
    print(f"Атрибуция сохранена: {args.data / 'fishvista_attributions.csv'}")


if __name__ == "__main__":
    main()
