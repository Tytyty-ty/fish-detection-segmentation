from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from constants import (
    DEFAULT_BASE_MODEL_WEIGHTS,
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE,
    DEFAULT_IMAGE_RESULTS_DIR,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_PROJECT_TRAINED_WEIGHTS,
    DEFAULT_VIDEO_RESULTS_DIR,
)

def load_model(weights: str | None) -> YOLO:
    if weights:
        weight_path = Path(weights)
        if (
            (weight_path.parent != Path(".") or weight_path.is_absolute())
            and not weight_path.is_file()
        ):
            raise FileNotFoundError(f"Не найдены веса модели: {weight_path}")
        selected = weights
    elif DEFAULT_PROJECT_TRAINED_WEIGHTS.is_file():
        selected = str(DEFAULT_PROJECT_TRAINED_WEIGHTS)
    else:
        selected = DEFAULT_BASE_MODEL_WEIGHTS
        print(
            "Предупреждение: модель fish ещё не обучена. "
            "Загружаю общую YOLO11-seg; она не обучена распознавать класс fish."
        )
    return YOLO(selected)


def _predict(
    model: YOLO, frame: np.ndarray, confidence: float, image_size: int
) -> np.ndarray:
    results = model.predict(
        source=frame,
        conf=confidence,
        imgsz=image_size,
        retina_masks=True,
        verbose=False,
    )
    if not results:
        raise RuntimeError("Модель не вернула результат для кадра.")
    return results[0].plot()


def _read_image(path: Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"OpenCV не смог прочитать изображение: {path}")
    return frame


def _write_image(path: Path, image: np.ndarray) -> None:
    if not path.suffix:
        raise ValueError(f"Укажите расширение файла результата: {path}")
    success, encoded = cv2.imencode(path.suffix, image)
    if not success:
        raise OSError(f"Не удалось закодировать изображение: {path}")
    encoded.tofile(path)


def _show(frame: np.ndarray, window_name: str, enabled: bool) -> int:
    if not enabled:
        return -1
    cv2.imshow(window_name, frame)
    return cv2.waitKey(1) & 0xFF


def run_image(
    model: YOLO,
    source: Path,
    output: Path,
    confidence: float,
    image_size: int,
    show: bool,
) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Не найдено изображение: {source}")
    frame = _read_image(source)
    annotated = _predict(model, frame, confidence, image_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_image(output, annotated)
    print(f"Результат сохранён: {output}")
    if show:
        cv2.imshow("Fish detection and segmentation", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_stream(
    model: YOLO,
    source: int | str,
    output: Path | None,
    confidence: float,
    image_size: int,
    show: bool,
) -> None:
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Не удалось открыть источник видеопотока: {source}")

    writer: cv2.VideoWriter | None = None
    frame_count = 0
    started_at = time.perf_counter()
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame is None:
                raise RuntimeError("Видеопоток вернул пустой кадр.")

            annotated = _predict(model, frame, confidence, image_size)
            frame_count += 1
            elapsed = max(time.perf_counter() - started_at, 1e-6)
            cv2.putText(
                annotated,
                f"FPS: {frame_count / elapsed:.1f}",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if output is not None and writer is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                fps = capture.get(cv2.CAP_PROP_FPS)
                if fps <= 0 or fps > 240:
                    fps = 25.0
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(
                    str(output),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise OSError(f"Не удалось создать видеофайл: {output}")

            if writer is not None:
                writer.write(annotated)
            key = _show(annotated, "Fish detection and segmentation", show)
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    if frame_count == 0:
        raise RuntimeError(f"Видеопоток не содержит читаемых кадров: {source}")
    print(f"Обработано кадров: {frame_count}")
    if output is not None:
        print(f"Результат сохранён: {output}")


def _add_inference_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", help="Путь к весам; по умолчанию используются best.pt.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE, help="Порог уверенности.")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMAGE_SIZE, help="Размер входного изображения.")
    parser.add_argument("--no-display", action="store_true", help="Не открывать окно OpenCV.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Распознавание и сегментация рыб на изображениях и видеопотоке."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    image_parser = commands.add_parser("image", help="Обработать изображение.")
    image_parser.add_argument("source", type=Path)
    image_parser.add_argument("--output", type=Path)
    _add_inference_options(image_parser)

    video_parser = commands.add_parser("video", help="Обработать видеофайл.")
    video_parser.add_argument("source", type=Path)
    video_parser.add_argument("--output", type=Path)
    video_parser.add_argument("--no-save", action="store_true")
    _add_inference_options(video_parser)

    webcam_parser = commands.add_parser("webcam", help="Обработать веб-камеру.")
    webcam_parser.add_argument("--camera", type=int, default=DEFAULT_CAMERA_INDEX)
    webcam_parser.add_argument("--output", type=Path)
    _add_inference_options(webcam_parser)

    args = parser.parse_args()
    if not 0 < args.conf <= 1:
        parser.error("--conf должен быть больше 0 и не больше 1.")
    if args.imgsz < 32:
        parser.error("--imgsz должен быть не меньше 32.")

    model = load_model(args.weights)
    if args.command == "image":
        output = (
            args.output
            or DEFAULT_IMAGE_RESULTS_DIR / f"{args.source.stem}_seg.jpg"
        )
        run_image(
            model, args.source, output, args.conf, args.imgsz, not args.no_display
        )
    elif args.command == "video":
        if not args.source.is_file():
            raise FileNotFoundError(f"Не найден видеофайл: {args.source}")
        output = args.output
        if output is None and not args.no_save:
            output = DEFAULT_VIDEO_RESULTS_DIR / f"{args.source.stem}_seg.mp4"
        run_stream(
            model, str(args.source), output, args.conf, args.imgsz, not args.no_display
        )
    else:
        run_stream(
            model, args.camera, args.output, args.conf, args.imgsz, not args.no_display
        )


if __name__ == "__main__":
    main()
