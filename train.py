from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from constants import (
    DEFAULT_BASE_MODEL_WEIGHTS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_FISH_DATASET_CONFIG,
    DEFAULT_EPOCHS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PATIENCE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RUN_NAME,
    DEFAULT_RUNS_DIR,
    DEFAULT_TRAIN_DEVICE,
    DEFAULT_WORKERS,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Дообучает YOLO11-seg на датасете с масками рыб."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_FISH_DATASET_CONFIG,
        help="Конфигурация YOLO-датасета.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_BASE_MODEL_WEIGHTS,
        help="Предобученные веса сегментационной модели Ultralytics.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=DEFAULT_TRAIN_DEVICE, help="Например: cpu или 0.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--name", default=DEFAULT_RUN_NAME)
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(
            f"Не найден {args.data}. Сначала запустите: python prepare_dataset.py"
        )
    if args.epochs < 1 or args.imgsz < 32 or args.batch < 1:
        parser.error("--epochs, --imgsz и --batch должны быть положительными.")

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        name=args.name,
        exist_ok=True,
        seed=DEFAULT_RANDOM_SEED,
        plots=True,
    )
    best_weights = DEFAULT_RUNS_DIR / args.name / "weights" / "best.pt"
    print(f"Обучение завершено. Лучшие веса: {best_weights}")


if __name__ == "__main__":
    main()
