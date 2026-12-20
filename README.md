# Fish Detection and Segmentation

YOLO11 instance-segmentation pipeline for training a fish detector and running inference on images, video files, and live camera streams. The repository contains the data preparation, training, evaluation, and inference entry points; datasets and model checkpoints are generated locally.

## Capabilities

- Convert public fish polygon annotations into YOLO segmentation format.
- Fine-tune an Ultralytics YOLO11-seg model and evaluate box and mask metrics.
- Run the same inference interface on images, video files, and webcams.
- Save annotated outputs or display a live preview with an FPS counter.

## Requirements

- Python 3.13 (tested)
- Dependencies from [`requirements.txt`](./requirements.txt)
- Network access for the initial dataset and model-weight downloads

Create an isolated environment from the repository root.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

CPU execution is supported. For CUDA training, install a PyTorch build compatible with the local CUDA environment before installing the remaining project dependencies.

## Quick start

Run all commands from the repository root:

```powershell
# Download and convert the primary dataset
python prepare_dataset.py

# Train the default model
python train.py --epochs 50 --imgsz 640 --batch 4 --name fish

# Evaluate the best checkpoint on the dataset test split
python evaluate.py --weights runs/segment/fish/weights/best.pt

# Start webcam inference
python detect.py webcam --weights runs/segment/fish/weights/best.pt
```

The training script defaults to `datasets/fish/data.yaml`, `yolo11n-seg.pt`, 50 epochs, image size 640, batch size 4, and experiment name `fish`. Use `--device cpu` to force CPU execution or `--device 0` to select the first CUDA device.

`prepare_webcam_examples.py` is intentionally local-only: it contains frame-specific prompts for private webcam samples, is excluded by `.gitignore`, and is not available in a fresh clone. The standard webcam inference command above does not depend on it.

## Data pipeline

`prepare_dataset.py` downloads the public [peixos-fish dataset](https://huggingface.co/datasets/Francesco/peixos-fish), converts its COCO polygon annotations to YOLO segmentation labels, and writes the result to `datasets/fish/`. The script combines the fish categories into the target class `fish` and excludes non-fish annotations. If the output already exists, choose another destination with `--output`.

You do not need to provide any photos for the standard workflow: the dataset is downloaded automatically. Optional background photos can be placed in `images/negative/` before running `prepare_dataset.py`; they are added to the training split with empty labels so the model learns what is not a fish. They are not a substitute for labeled fish examples.

To add your own fish photos, first prepare the dataset, then add each image to `datasets/fish/images/train/` and its matching segmentation label to `datasets/fish/labels/train/` (same filename with a `.txt` extension). Each label file must use YOLO segmentation format: one line per fish, starting with class ID `0`, followed by normalized polygon coordinates in `x1 y1 x2 y2 ...` order. Photos alone are not enough for supervised fish training; annotate the fish masks before training. Keep validation and test images separate from training images.

The source dataset is published under CC BY 4.0. Preserve its attribution and license terms when redistributing the data. The repository does not include downloaded datasets.

Additional data-preparation scripts are available for [Aquarium Qlnqy](https://huggingface.co/datasets/LibreYOLO/aquarium-qlnqy) and [Fish-Vista](https://huggingface.co/datasets/imageomics/fish-vista). They use different annotation formats and licensing conditions; review the relevant script and generated attribution metadata before using or redistributing those datasets.

## Training and evaluation

By default, `train.py` initializes Ultralytics YOLO11-seg from the pretrained `yolo11n-seg.pt` checkpoint and fine-tunes it on the single `fish` class described by `data.yaml`. It validates during training, stops early when validation does not improve for the configured patience (15 epochs by default), and saves checkpoints and plots under `runs/segment/<name>/`. The best checkpoint is `weights/best.pt`.

The defaults are 50 epochs, 640-pixel images, batch size 4, and automatic device selection. More epochs do not guarantee better detections; compare validation results and inspect predictions. The test split is reserved for final evaluation and should not be used to tune training.

```powershell
python train.py `
  --data datasets/fish/data.yaml `
  --model yolo11n-seg.pt `
  --epochs 50 `
  --imgsz 640 `
  --batch 4 `
  --name fish
```

Evaluate the best weights on the held-out `test` split:

```powershell
python evaluate.py `
  --data datasets/fish/data.yaml `
  --weights runs/segment/fish/weights/best.pt `
  --imgsz 640
```

Evaluation reports box and mask mAP at IoU 0.5 and 0.5:0.95.

To initialize a new training run from an existing fish checkpoint instead of the general pretrained weights, pass it with `--model` and choose a new run name:

```powershell
python train.py `
  --data datasets/fish/data.yaml `
  --model runs/segment/fish/weights/best.pt `
  --epochs 30 `
  --name fish-custom
```

## Inference

Pass a trained checkpoint explicitly to avoid accidentally using the general-purpose fallback model:

```powershell
# Image
python detect.py image path\to\image.jpg `
  --weights runs/segment/fish/weights/best.pt `
  --conf 0.25 --imgsz 640

# Video file
python detect.py video path\to\video.mp4 `
  --weights runs/segment/fish/weights/best.pt `
  --output videos\results\annotated.mp4

# Webcam (camera index 0)
python detect.py webcam --camera 0 `
  --weights runs/segment/fish/weights/best.pt `
  --conf 0.25 --imgsz 640
```

`--conf` controls the confidence threshold, `--imgsz` sets the inference size, and `--no-display` disables the OpenCV window. Press `q` or `Esc` to stop a live stream.

By default, image results are saved to `images/results/`; video-file results are saved to `videos/results/`. Webcam output is not recorded unless `--output` is supplied. Use `--no-save` to disable saving for video-file inference.

When `--weights` is omitted, `detect.py` uses `runs/segment/fish/weights/best.pt` if present. Otherwise, it loads the general YOLO11-seg checkpoint; that fallback is not trained specifically to recognize fish.

## Tests

```powershell
python -m unittest discover -s tests -v
```

The tests cover data conversion, annotation handling, image/video I/O, and selected evaluation helpers. They do not download datasets or train model weights.

## Project structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── constants.py
├── capture_webcam_examples.py
├── detect.py
├── evaluate.py
├── evaluate_aquarium.py
├── prepare_aquarium.py
├── prepare_dataset.py
├── prepare_fishvista.py
├── prepare_local_examples.py
├── train.py
└── tests/
    ├── test_detect_io.py
    ├── test_detect_stream.py
    ├── test_prepare_aquarium.py
    ├── test_prepare_dataset.py
    ├── test_prepare_fishvista.py
    └── test_prepare_local_examples.py
```

### Main modules

- `constants.py` — shared paths, dataset metadata, class mappings, and command defaults.
- `prepare_dataset.py` — downloads the primary dataset and converts its annotations to YOLO segmentation format.
- `prepare_aquarium.py`, `prepare_fishvista.py` — optional pipelines for additional public datasets.
- `prepare_local_examples.py` — optional SAM-based masks for local fish examples; not needed for the standard dataset workflow.
- `capture_webcam_examples.py` — captures local webcam frames for dataset work.
- `train.py` — fine-tunes the segmentation model.
- `evaluate.py`, `evaluate_aquarium.py` — evaluate model quality on dataset test splits.
- `detect.py` — runs image, video-file, and webcam inference.
- `tests/` — unit tests for data preparation, evaluation helpers, and image/video I/O.

Datasets, local images and videos, downloaded model weights, training runs, and virtual environments are generated or machine-specific assets. They are excluded from Git by `.gitignore` and are created locally as needed.
