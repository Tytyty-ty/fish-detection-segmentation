from __future__ import annotations

import cv2

from constants import DEFAULT_CAPTURE_FRAME_COUNT, DEFAULT_WEBCAM_SOURCE_DIR


def main() -> None:
    DEFAULT_WEBCAM_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Не удалось открыть веб-камеру с индексом 0.")

    next_index = 1
    while (DEFAULT_WEBCAM_SOURCE_DIR / f"webcam_{next_index:02d}.jpg").exists():
        next_index += 1

    saved = 0
    try:
        while saved < DEFAULT_CAPTURE_FRAME_COUNT:
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError("Не удалось получить кадр с веб-камеры.")

            preview = frame.copy()
            cv2.putText(
                preview,
                f"SPACE: save raw frame ({saved}/{DEFAULT_CAPTURE_FRAME_COUNT})  Q: finish",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("Capture raw fish training frames", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key == ord(" "):
                output = DEFAULT_WEBCAM_SOURCE_DIR / f"webcam_{next_index:02d}.jpg"
                encoded_success, encoded = cv2.imencode(".jpg", frame)
                if not encoded_success:
                    raise OSError("Не удалось закодировать кадр веб-камеры.")
                encoded.tofile(output)
                next_index += 1
                saved += 1
                print(f"Сохранён исходный кадр: {output}")
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"Сохранено исходных кадров: {saved}.")


if __name__ == "__main__":
    main()
