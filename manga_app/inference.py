"""Checkpoint loading and inference helpers."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .imaging import colorize_pil
from .models import build_model, count_parameters
from .training import load_autoencoder_state_dict, load_generator_state_dict


def normalize_model_type(model_type: str) -> str:
    key = str(model_type).lower()
    if key in ("pix2pix", "unet", "pix2pix (unet)"):
        return "pix2pix"
    if key in ("autoencoder", "autoencoder baseline"):
        return "autoencoder"
    raise ValueError(f"Unknown model type: {model_type!r}")


def load_model_for_inference(model_type: str, checkpoint_path, device: torch.device):
    """Instantiate the right architecture and load a checkpoint for inference."""
    kind = normalize_model_type(model_type)
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        if kind == "autoencoder":
            state_dict = load_autoencoder_state_dict(checkpoint_path)
            model = build_model(kind, device)
        else:
            state_dict = load_generator_state_dict(checkpoint_path)
            first_weight = state_dict.get("encoder.0.0.weight")
            in_channels = int(first_weight.shape[1]) if first_weight is not None else 3
            if in_channels == 7:
                # Hint-guided UNet checkpoint (grayscale + hint RGB + hint mask).
                model = build_model("pix2pix_hint", device)
            elif in_channels == 3:
                model = build_model(kind, device)
            else:
                raise ValueError(f"Unsupported generator input channels: {in_channels}")
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise ValueError(
            f"Could not load this checkpoint as {kind}: {type(exc).__name__}: {exc}"
        ) from exc

    model.eval()
    return model


def model_summary(model: torch.nn.Module) -> str:
    return f"{count_parameters(model):,} parameters"


def colorize(
    image: Image.Image,
    model_type: str,
    checkpoint_path,
    device: torch.device,
    image_size: int = 256,
):
    """Load a checkpoint and colorize an image, returning ``(model, input_preview, output)``."""
    model = load_model_for_inference(model_type, checkpoint_path, device)
    input_preview, output = colorize_pil(image, model, device, image_size=image_size)
    return model, input_preview, output
