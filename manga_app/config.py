"""Paths, defaults and runtime helpers shared by the app and its modules."""

from __future__ import annotations

from pathlib import Path

import torch

# Project layout (all user-facing folders live next to app.py, not in the shell's CWD)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
AUTOENCODER_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints_autoencoder"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
AUTOENCODER_OUTPUT_DIR = PROJECT_ROOT / "outputs_autoencoder"
APP_OUTPUT_DIR = OUTPUT_DIR / "app"
APP_INFERENCE_DIR = APP_OUTPUT_DIR / "inference"
APP_EVAL_DIR = APP_OUTPUT_DIR / "eval"
APP_TRAIN_DIR = APP_OUTPUT_DIR / "train"

# Dataset
HF_DATASET = "MichaelP84/manga-colorization-dataset"
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_ROWS_PAGE_SIZE = 8
IMAGE_SIZE = 256

# Defaults matching the notebooks
DEFAULT_BATCH_SIZE = 16
DEFAULT_CACHE_SIZE = 1000
DEFAULT_EVAL_CACHE_SIZE = 200
DEFAULT_EVAL_BATCHES = 20
DEFAULT_SEED = 42
DEFAULT_EVAL_SEED = 123

AUTOENCODER_EPOCHS = 10

# Full training defaults aligned with manga_colorization.ipynb. The app trains
# from a configurable RAM cache (DEFAULT_CACHE_SIZE pairs), while the notebook
# keeps all 11,920 pairs in RAM and holds out 1,000 for validation.
PRETRAIN_EPOCHS = 30
GAN_EPOCHS = 8

LR_AE = 2e-4
LR_G = 2e-4
LR_D = 1e-4
LAMBDA_PIXEL = 120.0
LAMBDA_GAN = 1.0
VGG_WEIGHT = 0.03  # ImageNet-normalized VGG19 perceptual loss weight


def ensure_directories() -> None:
    """Create output/checkpoint folders if they do not exist yet."""
    for folder in (
        CHECKPOINT_DIR,
        AUTOENCODER_CHECKPOINT_DIR,
        OUTPUT_DIR,
        AUTOENCODER_OUTPUT_DIR,
        APP_INFERENCE_DIR,
        APP_EVAL_DIR,
        APP_TRAIN_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    """Pick CUDA, Apple MPS or CPU, whichever is available."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_label(device: torch.device) -> str:
    """Human-readable device description for the UI."""
    if device.type == "cuda":
        try:
            name = torch.cuda.get_device_name(device)
            memory = torch.cuda.get_device_properties(device).total_memory / 1e9
            return f"GPU: {name} ({memory:.1f} GB)"
        except Exception:
            return "GPU (CUDA)"
    if device.type == "mps":
        return "Apple GPU (MPS)"
    return "CPU (training will be slow)"
