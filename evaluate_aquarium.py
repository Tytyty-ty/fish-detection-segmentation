from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
from huggingface_hub import hf_hub_download, snapshot_download
from ultralytics import YOLO

from constants import (
    AQUARIUM_DATASET_ID,
    AQUARIUM_FISH_CLASS_IDS,
    DEFAULT_AQUARIUM_EVAL_IMAGE_SIZE,
    DEFAULT_CONFIDENCE,
    DEFAULT_CPU_DEVICE,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_TRAINED_WEIGHTS,
)
from prepare_aquarium import (
    Detection,
    match_detections,
    read_yolo_boxes,
)


def evaluate_aquarium_boxes(
    weights: Path,
    confidence: float = DEFAULT_CONFIDENCE,
    image_size: int = DEFAULT_AQUARIUM_EVAL_IMAGE_SIZE,
    device: str = DEFAULT_CPU_DEVICE,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, float | int]:
    if not weights.is_file():
        raise FileNotFoundError(f"Не найдены веса модели: {weights}.")

    source_root = Path(
        snapshot_download(
            repo_id=AQUARIUM_DATASET_ID,
            repo_type="dataset",
            allow_patterns=("test/labels/*",),
        )
    )
    label_paths = sorted((source_root / "test" / "labels").glob("*.txt"))
    if not label_paths:
        raise FileNotFoundError("В Aquarium Qlnqy нет тестовых аннотаций.")

    image_paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(
                hf_hub_download,
                repo_id=AQUARIUM_DATASET_ID,
                repo_type="dataset",
                filename=f"test/images/{label_path.stem}.jpg",
            ): label_path.stem
            for label_path in label_paths
        }
        for future in as_completed(futures):
            image_paths[futures[future]] = Path(future.result())

    model = YOLO(str(weights))
    totals = {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
    for label_path in label_paths:
        image_path = image_paths[label_path.stem]
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Не удалось прочитать изображение {image_path}.")
        height, width = image.shape[:2]
        ground_truth = [
            (
                max(0.0, (cx - box_width / 2) * width),
                max(0.0, (cy - box_height / 2) * height),
                min(float(width), (cx + box_width / 2) * width),
                min(float(height), (cy + box_height / 2) * height),
            )
            for class_id, cx, cy, box_width, box_height in read_yolo_boxes(label_path)
            if class_id in AQUARIUM_FISH_CLASS_IDS
        ]
        result = model.predict(
            str(image_path),
            conf=confidence,
            imgsz=image_size,
            device=device,
            verbose=False,
        )[0]
        predictions: list[Detection] = []
        if result.boxes is not None:
            coordinates = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            predictions = [
                (float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score))
                for box, score in zip(coordinates, scores, strict=True)
            ]
        true_positives, false_positives, false_negatives = match_detections(
            predictions, ground_truth, iou_threshold
        )
        totals["true_positives"] += true_positives
        totals["false_positives"] += false_positives
        totals["false_negatives"] += false_negatives

    tp, fp, fn = (
        totals["true_positives"],
        totals["false_positives"],
        totals["false_negatives"],
    )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        **totals,
        "images": len(label_paths),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Считает precision/recall/F1 по человеко-размеченным fish-boxes "
            "отложенного Aquarium Qlnqy test split."
        )
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_TRAINED_WEIGHTS,
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_AQUARIUM_EVAL_IMAGE_SIZE)
    parser.add_argument("--device", default=DEFAULT_CPU_DEVICE)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU_THRESHOLD)
    args = parser.parse_args()
    if not 0 < args.conf <= 1 or not 0 < args.iou <= 1 or args.imgsz < 32:
        parser.error("--conf и --iou должны быть в (0, 1], --imgsz не меньше 32.")

    metrics = evaluate_aquarium_boxes(
        args.weights, args.conf, args.imgsz, args.device, args.iou
    )
    print(
        f"Aquarium test ({metrics['images']} images, conf={args.conf:.2f}, "
        f"IoU={args.iou:.2f}): "
        f"P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, "
        f"F1={metrics['f1']:.3f}; "
        f"TP={metrics['true_positives']}, FP={metrics['false_positives']}, "
        f"FN={metrics['false_negatives']}."
    )


if __name__ == "__main__":
    main()
