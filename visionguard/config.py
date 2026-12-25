"""Paths, model identifiers and decision thresholds."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmark"
BENCHMARK_IMAGES_DIR = PROJECT_ROOT / "data" / "images_coco"
REAL_OUTPUTS_DIR = PROJECT_ROOT / "data" / "real_outputs"
REAL_OUTPUTS_IMAGES_DIR = PROJECT_ROOT / "data" / "images_open_images"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
RESULTS_DIR = PROJECT_ROOT / "results"
CALIBRATION_FILE = Path(__file__).resolve().parent / "calibration.json"

DETECTOR_WEIGHTS = PROJECT_ROOT / "yolov8s-worldv2.pt"
CLIP_MODEL = "openai/clip-vit-base-patch32"
VQA_MODEL = "dandelin/vilt-b32-finetuned-vqa"

# P(true) at or above SUPPORT is SUPPORTED, at or below CONTRADICT is CONTRADICTED, in between abstains.
SUPPORT_THRESHOLD = 0.60
CONTRADICT_THRESHOLD = 0.40

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def get_device() -> str:
    """VISIONGUARD_DEVICE if set, otherwise the best available accelerator."""
    import torch

    requested = os.getenv("VISIONGUARD_DEVICE", "auto").lower()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
