"""Image/tensor conversion, inference and visualisation helpers.

These helpers intentionally avoid torchvision transforms so inference and the
autoencoder baseline work with just torch, numpy and Pillow installed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw

_RESAMPLING = getattr(Image, "Resampling", Image)
BICUBIC = _RESAMPLING.BICUBIC


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a float32 CHW tensor in [-1, 1]."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    array = np.ascontiguousarray(array / 127.5 - 1.0)
    return torch.from_numpy(array).permute(2, 0, 1)


def tensor_to_pil(tensor: torch.Tensor, minus_one_to_one: bool = True) -> Image.Image:
    """Convert a CHW tensor to a PIL RGB image.

    Use ``minus_one_to_one=True`` for model outputs in [-1, 1] and ``False``
    for tensors already in [0, 1].
    """
    t = tensor.detach().cpu().float()
    if minus_one_to_one:
        t = torch.clamp(t, -1.0, 1.0) * 0.5 + 0.5
    else:
        t = torch.clamp(t, 0.0, 1.0)
    array = (t.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def resize_pair(image: Image.Image, image_size: int = 256) -> Image.Image:
    return image.resize((image_size, image_size), resample=BICUBIC)


def save_pil(image: Image.Image, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return path


def preserve_input_luminance(
    input_image: Image.Image,
    colorized_image: Image.Image,
) -> Image.Image:
    """Keep the input's CIELAB lightness and take the model's predicted chroma.

    The luminance channel of a B&W manga page carries the line art. Copying it
    from the input (instead of using the model's slightly blurry L channel)
    keeps lines crisp while retaining the predicted ``a*``/``b*`` colors.
    """
    gray_rgb = input_image.convert("L").convert("RGB")
    input_lab = gray_rgb.convert("LAB")
    output_lab = colorized_image.convert("LAB")
    l_channel = input_lab.getchannel("L")
    _, a_channel, b_channel = output_lab.split()
    return Image.merge("LAB", (l_channel, a_channel, b_channel)).convert("RGB")


def strokes_to_hint_image(strokes, size: int = 256) -> Image.Image:
    """Rasterize canvas brush strokes into an RGBA hint map for ``HintUNet``.

    Each stroke is a dict ``{"points": [[x, y], ...], "r": radius, "color": "#rrggbb"}``
    with ``x``, ``y`` and ``r`` normalized by the image width/height (0..1).
    Transparent pixels mean "no hint".
    """
    canvas = Image.new("RGBA", (int(size), int(size)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for stroke in strokes or []:
        try:
            r, g, b = ImageColor.getrgb(str(stroke.get("color", "#ff7a00")))[:3]
        except (ValueError, TypeError):
            r, g, b = 255, 122, 0
        radius = max(1.0, float(stroke.get("r", 0.03)) * size)
        raw_points = stroke.get("points") or [[stroke.get("x", 0.5), stroke.get("y", 0.5)]]
        points = [(float(p[0]) * size, float(p[1]) * size) for p in raw_points]
        fill = (r, g, b, 255)
        if len(points) > 1:
            draw.line(points, fill=fill, width=max(1, int(round(2 * radius))), joint="curve")
        for x, y in points:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)
    return canvas


def hint_channels_from_image(hint_map: Image.Image, image_size: int, device) -> torch.Tensor:
    """Convert an RGBA hint map to the 4-channel hint tensor expected by ``HintUNet``.

    Returns ``(1, 4, image_size, image_size)``: hint RGB in ``[-1, 1]`` (zero where
    unpainted) followed by the hint mask in ``[0, 1]``.
    """
    rgba = hint_map.convert("RGBA")
    if rgba.size != (image_size, image_size):
        rgba = rgba.resize((image_size, image_size), resample=BICUBIC)
    array = np.asarray(rgba, dtype=np.float32) / 255.0
    mask = (array[..., 3] > 0.5).astype(np.float32)
    rgb = array[..., :3] * 2.0 - 1.0
    hint = np.concatenate([rgb * mask[..., None], mask[..., None]], axis=-1)
    tensor = torch.from_numpy(np.ascontiguousarray(hint)).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def lab_colorize_tensor(
    model: torch.nn.Module,
    rgb01: torch.Tensor,
    hint: torch.Tensor | None = None,
    tta: bool = True,
) -> torch.Tensor:
    """Run a Lab colorizer (``HintDDColor``) and return sRGB ``[0, 1]`` predictions.

    ``rgb01`` is the grayscale input replicated to 3 channels in ``[0, 1]``.
    Its CIELAB ``L`` is rendered as neutral grayscale sRGB (``a = b = 0``) and
    passed to the model to predict ``ab``; the final sRGB image combines the
    input ``L`` with the predicted ``ab``. With ``tta=True`` the prediction is
    averaged with a horizontally flipped pass (flip-TTA, as used in the
    clean-test evaluation).
    """
    from .hint_ddcolor import lab_to_rgb, rgb_to_lab

    L, _ = rgb_to_lab(rgb01)
    zero_ab = torch.zeros(
        rgb01.size(0), 2, rgb01.size(2), rgb01.size(3),
        device=rgb01.device, dtype=rgb01.dtype,
    )
    gray_rgb = lab_to_rgb(L, zero_ab)
    accepts_hints = bool(getattr(model, "accepts_hints", False))
    ab = model(gray_rgb, hint) if accepts_hints else model(gray_rgb)
    if tta:
        gray_flip = torch.flip(gray_rgb, dims=[3])
        hint_flip = torch.flip(hint, dims=[3]) if hint is not None else None
        ab_flip = model(gray_flip, hint_flip) if accepts_hints else model(gray_flip)
        ab = 0.5 * (ab + torch.flip(ab_flip, dims=[3]))
    return lab_to_rgb(L, ab.float())


def colorize_pil(
    image: Image.Image,
    model: torch.nn.Module,
    device: torch.device,
    image_size: int = 256,
    preserve_luminance: bool = True,
    hint_map: Image.Image | None = None,
    tta: bool = True,
) -> tuple[Image.Image, Image.Image]:
    """Colorize one image.

    Returns ``(input_preview, colorized_output)`` as PIL images at the original
    resolution. The input is converted to grayscale, resized to
    ``image_size x image_size`` for the model, then the output is resized back.
    With ``preserve_luminance=True`` (default) the output keeps the input's
    CIELAB lightness channel for sharp line art and takes only the model's
    predicted chroma.

    For hint-guided checkpoints (``HintUNet`` or ``HintDDColor``), pass
    ``hint_map`` as an RGBA PIL image where painted pixels carry a color and
    transparent pixels mean "no hint". A ``None`` hint map falls back to
    automatic colorization. ``HintDDColor`` checkpoints are Lab colorizers:
    they already keep the input lightness, and ``tta=True`` (default) enables
    flip-TTA for them (ignored by the other architectures).
    """
    rgb = image.convert("RGB")
    original_size = rgb.size
    gray = rgb.convert("L")

    gray_resized = resize_pair(gray, image_size).convert("RGB")
    input_tensor = pil_to_tensor(gray_resized).unsqueeze(0).to(device)
    is_lab = bool(getattr(model, "is_lab_colorizer", False))

    model.eval()
    with torch.no_grad():
        hint = None
        if getattr(model, "accepts_hints", False):
            if hint_map is not None:
                hint = hint_channels_from_image(hint_map, image_size, device)
            else:
                hint = torch.zeros(1, 4, image_size, image_size, device=device)

        if is_lab:
            output_rgb01 = lab_colorize_tensor(
                model, input_tensor * 0.5 + 0.5, hint=hint, tta=tta
            ).squeeze(0).detach().cpu()
            output_image = tensor_to_pil(output_rgb01, minus_one_to_one=False)
        else:
            if hint is not None:
                output_tensor = model(input_tensor, hint).squeeze(0).detach().cpu()
            else:
                output_tensor = model(input_tensor).squeeze(0).detach().cpu()
            output_image = tensor_to_pil(output_tensor, minus_one_to_one=True)

    if output_image.size != original_size:
        output_image = output_image.resize(original_size, resample=BICUBIC)
    if preserve_luminance:
        output_image = preserve_input_luminance(gray, output_image)

    input_preview = gray.convert("RGB")
    return input_preview, output_image


def make_sample_grid(
    model: torch.nn.Module,
    bw_batch: torch.Tensor,
    color_batch: torch.Tensor,
    device: torch.device,
    max_items: int = 3,
    gap: int = 6,
) -> Image.Image:
    """Build a 3-row grid: B&W input / model output / ground truth."""
    n = min(int(max_items), int(bw_batch.shape[0]))
    if n <= 0:
        raise ValueError("Empty batch; cannot build a sample grid.")

    bw = bw_batch[:n].detach().cpu()
    target = color_batch[:n].detach().cpu()
    is_lab = bool(getattr(model, "is_lab_colorizer", False))

    model.eval()
    with torch.no_grad():
        bw_dev = bw_batch[:n].to(device)
        if is_lab:
            outputs = lab_colorize_tensor(model, bw_dev * 0.5 + 0.5, tta=False).detach().cpu()
        else:
            outputs = model(bw_dev).detach().cpu()

    tiles = [[tensor_to_pil(bw[i]) for i in range(n)],
             [tensor_to_pil(outputs[i], minus_one_to_one=not is_lab) for i in range(n)],
             [tensor_to_pil(target[i]) for i in range(n)]]

    size = tiles[0][0].size[0]
    width = n * size + (n - 1) * gap
    height = 3 * size + 2 * gap
    grid = Image.new("RGB", (width, height), color=(255, 255, 255))
    for row_idx, row in enumerate(tiles):
        y = row_idx * (size + gap)
        for col_idx, tile in enumerate(row):
            x = col_idx * (size + gap)
            if tile.size != (size, size):
                tile = tile.resize((size, size), resample=BICUBIC)
            grid.paste(tile, (x, y))
    return grid


def save_history_plot(history: dict, path: Path) -> Path | None:
    """Save a simple loss-curve PNG if matplotlib is available."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in ("g_total", "g_l1", "g_gan", "d") if k in history and history[k]]
    if not keys:
        return None

    fig, axes = plt.subplots(1, len(keys), figsize=(5 * len(keys), 4), squeeze=False)
    axes = axes[0]
    titles = {
        "g_total": "Generator Total Loss",
        "g_l1": "Generator L1 Loss",
        "g_gan": "Generator GAN Loss",
        "d": "Discriminator Loss",
    }
    for ax, key in zip(axes, keys):
        values = history[key]
        ax.plot(range(1, len(values) + 1), values, marker="o", linewidth=2)
        ax.set_title(titles.get(key, key))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path
