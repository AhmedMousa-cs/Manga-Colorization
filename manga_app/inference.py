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
    if key in ("hintddcolor", "hint_ddcolor", "ddcolor", "ddcolor-artistic", "hintddcolor (ddcolor-artistic)"):
        return "hintddcolor"
    if key in ("autoencoder", "autoencoder baseline"):
        return "autoencoder"
    raise ValueError(f"Unknown model type: {model_type!r}")


def _is_hint_ddcolor_state_dict(state_dict: dict) -> bool:
    return any(key.startswith("base.encoder.") for key in state_dict)


def load_model_for_inference(model_type: str, checkpoint_path, device: torch.device):
    """Instantiate the right architecture and load a checkpoint for inference.

    The architecture is auto-detected from the weights: ``HintDDColor``
    (``base.encoder.*`` + ``hint_shortcut.weight``), 7-channel ``HintUNet``,
    3-channel Pix2Pix ``UNet`` or the ``Autoencoder``. Passing
    ``"hintddcolor"`` / ``"ddcolor"`` explicitly also works.
    """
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
            if _is_hint_ddcolor_state_dict(state_dict):
                if "hint_shortcut.weight" not in state_dict:
                    raise ValueError("DDColor checkpoint is missing the hint_shortcut weights")
                model = build_model("hintddcolor", device)
            elif kind == "hintddcolor":
                raise ValueError("Checkpoint does not contain HintDDColor weights")
            else:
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
