from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from constants import (
    DEFAULT_FISH_DATASET_CONFIG,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_TRAIN_DEVICE,
    DEFAULT_TRAINED_WEIGHTS,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Измеряет качество обученной модели на отложенной тестовой выборке."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_TRAINED_WEIGHTS,
        help="Путь к лучшим весам сегментационной модели.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_FISH_DATASET_CONFIG,
        help="Конфигурация YOLO-датасета.",
    )
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--device", default=DEFAULT_TRAIN_DEVICE, help="Например: cpu или 0.")
    args = parser.parse_args()

    if not args.weights.is_file():
        raise FileNotFoundError(f"Не найдены веса модели: {args.weights}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Не найдена конфигурация датасета: {args.data}")
    if args.imgsz < 32:
        parser.error("--imgsz должен быть не меньше 32.")

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(args.data),
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
    )
    print(
        "Тестовые метрики: "
        f"box mAP50={metrics.box.map50:.4f}, "
        f"box mAP50-95={metrics.box.map:.4f}, "
        f"mask mAP50={metrics.seg.map50:.4f}, "
        f"mask mAP50-95={metrics.seg.map:.4f}"
    )


if __name__ == "__main__":
    main()
