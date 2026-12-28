"""Training, evaluation and checkpoint utilities for Manga Colorization Studio."""

from __future__ import annotations

import shutil
import time
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    LAMBDA_GAN,
    LAMBDA_PIXEL,
    PROJECT_ROOT,
    VGG_WEIGHT,
)
from .data import DependencyError

CHECKPOINT_EXTENSIONS = {".pth", ".pt", ".ckpt"}


# ---------------------------------------------------------------------------
# Losses and evaluation
# ---------------------------------------------------------------------------

class VGGPerceptualLoss(nn.Module):
    """MSE between ImageNet-normalized VGG19 features (first 16 layers).

    The generator output and targets are in ``[-1, 1]``; they are converted to
    ``[0, 1]`` and normalized with the ImageNet mean/std before entering VGG19,
    matching the training notebook.
    """

    def __init__(self, device):
        super().__init__()
        try:
            import torchvision.models as models
        except Exception as exc:  # pragma: no cover - depends on environment
            raise DependencyError(
                "The 'torchvision' package is required for Pix2Pix Stage 1 (VGG19 perceptual loss). "
                "Install app requirements first: pip install -r requirements-app.txt"
            ) from exc
        try:
            vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        except Exception as exc:
            raise RuntimeError(
                "Could not download/load VGG19 pretrained weights. Check your internet connection."
            ) from exc
        self.slice = nn.Sequential(*list(vgg.children())[:16]).eval()
        for param in self.slice.parameters():
            param.requires_grad = False
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.to(device)

    def forward(self, input, target):
        # Model tensors are in [-1, 1]; convert to [0, 1] then ImageNet-normalize for VGG.
        input_norm = ((input * 0.5 + 0.5) - self.imagenet_mean) / self.imagenet_std
        target_norm = ((target * 0.5 + 0.5) - self.imagenet_mean) / self.imagenet_std
        input_features = self.slice(input_norm)
        target_features = self.slice(target_norm)
        return F.mse_loss(input_features, target_features)


def calculate_psnr(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """Peak Signal-to-Noise Ratio in dB for tensors in [0, 1]."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float("inf")
    return (20 * torch.log10(1.0 / torch.sqrt(mse))).item()


def _batch_limit(loader, max_batches):
    total = len(loader)
    if max_batches is not None and max_batches > 0:
        return min(total, int(max_batches))
    return total


def evaluate(model, dataloader, device, max_batches=20, on_batch=None, tta: bool = False) -> dict:
    """Evaluate a generator/autoencoder on [0, 1] images. Returns L1, PSNR and batch count.

    ``HintDDColor`` checkpoints are LaB colorizers: the grayscale input is
    converted to CIELAB L, rendered as neutral grayscale sRGB, passed through
    the model to predict ``ab``, and converted back to sRGB for the L1/PSNR
    metrics. ``tta=True`` averages the prediction with a horizontally flipped
    pass (used only by Lab colorizers).
    """
    model.eval()
    l1_total = 0.0
    psnr_total = 0.0
    batch_count = 0
    eval_criterion = nn.L1Loss()
    limit = _batch_limit(dataloader, max_batches or 0)
    is_lab = bool(getattr(model, "is_lab_colorizer", False))

    with torch.no_grad():
        for i, (bw_imgs, color_imgs) in enumerate(dataloader):
            if limit and i >= limit:
                break
            bw_imgs, color_imgs = bw_imgs.to(device), color_imgs.to(device)
            if is_lab:
                from .imaging import lab_colorize_tensor

                outputs = lab_colorize_tensor(model, bw_imgs * 0.5 + 0.5, tta=tta) * 2.0 - 1.0
            else:
                outputs = model(bw_imgs)
            l1_total += eval_criterion(outputs, color_imgs).item()

            outputs_01 = torch.clamp(outputs * 0.5 + 0.5, 0, 1)
            targets_01 = torch.clamp(color_imgs * 0.5 + 0.5, 0, 1)
            psnr_total += calculate_psnr(outputs_01, targets_01)

            batch_count += 1
            if on_batch is not None:
                on_batch(batch_count, limit, {"l1": l1_total / batch_count, "psnr": psnr_total / batch_count})

    if batch_count == 0:
        return {"l1": 0.0, "psnr": 0.0, "batches": 0}
    return {"l1": l1_total / batch_count, "psnr": psnr_total / batch_count, "batches": batch_count}


# ---------------------------------------------------------------------------
# Training epochs
# ---------------------------------------------------------------------------

def train_autoencoder_epoch(model, dataloader, optimizer, criterion, device, max_batches=None, on_batch=None) -> float:
    """One epoch of L1 training for the Autoencoder baseline."""
    model.train()
    running_loss = 0.0
    n_batches = 0
    limit = _batch_limit(dataloader, max_batches)

    for i, (bw, color) in enumerate(dataloader):
        if max_batches and i >= max_batches:
            break
        bw, color = bw.to(device), color.to(device)

        optimizer.zero_grad()
        output = model(bw)
        loss = criterion(output, color)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n_batches += 1
        if on_batch is not None:
            on_batch(n_batches, limit, {"loss": loss.item()})

    return running_loss / max(n_batches, 1)


def train_pretrain_epoch(
    generator,
    dataloader,
    optimizer,
    criterion_pixel,
    perceptual_criterion,
    device,
    vgg_weight: float = VGG_WEIGHT,
    max_batches=None,
    on_batch=None,
) -> dict:
    """Stage 1: one epoch of L1 + VGG19 perceptual loss.

    When ``vgg_weight`` is 0 the perceptual branch is skipped entirely, which
    lets Quick tests run without downloading the pretrained VGG19 weights.
    """
    if vgg_weight > 0 and perceptual_criterion is None:
        raise ValueError("perceptual_criterion is required when vgg_weight > 0")
    generator.train()
    totals = {"total": 0.0, "l1": 0.0, "vgg": 0.0}
    n_batches = 0
    limit = _batch_limit(dataloader, max_batches)

    for i, (bw, color) in enumerate(dataloader):
        if max_batches and i >= max_batches:
            break
        bw, color = bw.to(device), color.to(device)

        optimizer.zero_grad()
        output = generator(bw)
        pixel_loss = criterion_pixel(output, color)
        if perceptual_criterion is not None and vgg_weight > 0:
            vgg_loss = perceptual_criterion(output, color)
            total_loss = pixel_loss + vgg_weight * vgg_loss
        else:
            vgg_loss = torch.zeros((), device=device)
            total_loss = pixel_loss
        total_loss.backward()
        optimizer.step()

        totals["total"] += total_loss.item()
        totals["l1"] += pixel_loss.item()
        totals["vgg"] += vgg_loss.item()
        n_batches += 1
        if on_batch is not None:
            on_batch(
                n_batches,
                limit,
                {"total": total_loss.item(), "l1": pixel_loss.item(), "vgg": vgg_loss.item()},
            )

    n = max(n_batches, 1)
    return {key: value / n for key, value in totals.items()}


def train_gan_epoch(
    generator,
    discriminator,
    dataloader,
    device,
    optimizer_G,
    optimizer_D,
    criterion_GAN,
    criterion_pixel,
    lambda_pixel: float = LAMBDA_PIXEL,
    lambda_gan: float = LAMBDA_GAN,
    max_batches=None,
    on_batch=None,
) -> dict:
    """Stage 2: one epoch of Pix2Pix training. Returns average losses."""
    generator.train()
    discriminator.train()
    totals = {"g_gan": 0.0, "g_l1": 0.0, "g_total": 0.0, "d": 0.0}
    n_batches = 0
    limit = _batch_limit(dataloader, max_batches)

    for i, (bw, real_color) in enumerate(dataloader):
        if max_batches and i >= max_batches:
            break
        bw = bw.to(device)
        real_color = real_color.to(device)

        # ---- Train discriminator ----
        optimizer_D.zero_grad()
        fake_color = generator(bw)

        real_pred = discriminator(bw, real_color)
        loss_D_real = criterion_GAN(real_pred, torch.ones_like(real_pred))

        fake_pred = discriminator(bw, fake_color.detach())
        loss_D_fake = criterion_GAN(fake_pred, torch.zeros_like(fake_pred))

        loss_D = 0.5 * (loss_D_real + loss_D_fake)
        loss_D.backward()
        optimizer_D.step()

        # ---- Train generator ----
        optimizer_G.zero_grad()
        pred_fake = discriminator(bw, fake_color)
        loss_G_GAN = criterion_GAN(pred_fake, torch.ones_like(pred_fake))
        loss_G_L1 = criterion_pixel(fake_color, real_color)
        loss_G = lambda_pixel * loss_G_L1 + lambda_gan * loss_G_GAN
        loss_G.backward()
        optimizer_G.step()

        values = {
            "g_gan": loss_G_GAN.item(),
            "g_l1": loss_G_L1.item(),
            "g_total": loss_G.item(),
            "d": loss_D.item(),
        }
        for key, value in values.items():
            totals[key] += value
        n_batches += 1
        if on_batch is not None:
            on_batch(n_batches, limit, values)

    n = max(n_batches, 1)
    return {key: value / n for key, value in totals.items()}


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def load_checkpoint_file(checkpoint_path, map_location="cpu"):
    """torch.load wrapper compatible with PyTorch 2.6+ weights_only defaults."""
    try:
        return torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location=map_location)


def _strip_module(state_dict: dict) -> dict:
    return {key.replace("module.", ""): value for key, value in state_dict.items()}


def _is_state_dict(value) -> bool:
    return isinstance(value, dict) and bool(value) and all(torch.is_tensor(v) for v in value.values())


def extract_state_dict(checkpoint, keys: tuple[str, ...]) -> dict:
    """Extract a model state dict from our checkpoint formats."""
    if isinstance(checkpoint, dict):
        for key in keys:
            candidate = checkpoint.get(key)
            if _is_state_dict(candidate):
                return _strip_module(candidate)
        if _is_state_dict(checkpoint):
            return _strip_module(checkpoint)
    raise ValueError("Checkpoint does not contain compatible model weights.")


def load_generator_state_dict(checkpoint_path) -> dict:
    """Load weights from pretrain, Pix2Pix or raw state-dict checkpoints."""
    ckpt = load_checkpoint_file(checkpoint_path, "cpu")
    return extract_state_dict(ckpt, ("generator", "generator_state", "model_state_dict", "state_dict"))


@lru_cache(maxsize=16)
def _generator_input_channels_cached(path_str: str, mtime_ns: int, size: int) -> int:
    state_dict = load_generator_state_dict(path_str)
    weight = state_dict.get("encoder.0.0.weight")
    return int(weight.shape[1]) if weight is not None and weight.ndim == 4 else 3


def generator_input_channels(checkpoint_path) -> int:
    """Return the generator's first-conv input channels (3 = plain, 7 = hint-guided)."""
    path = Path(checkpoint_path)
    stat = path.stat()
    return _generator_input_channels_cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=16)
def _checkpoint_model_family_cached(path_str: str, mtime_ns: int, size: int) -> str:
    state_dict = load_generator_state_dict(path_str)
    keys = set(state_dict)
    if any(key.startswith("base.encoder.") for key in keys):
        if "hint_shortcut.weight" in keys:
            return "hintddcolor"
        return "unknown"
    first_weight = state_dict.get("encoder.0.0.weight")
    if first_weight is not None and first_weight.ndim == 4:
        return "hintunet" if int(first_weight.shape[1]) == 7 else "unet"
    if "encoder.encoder.0.weight" in keys or "decoder.decoder.0.weight" in keys:
        return "autoencoder"
    return "unknown"


def checkpoint_model_family(checkpoint_path) -> str:
    """Detect the architecture stored in a checkpoint.

    Returns one of ``"hintddcolor"`` (fine-tuned DDColor-artistic with hint
    stem/shortcut), ``"hintunet"`` (7-channel hint-guided UNet), ``"unet"``
    (plain Pix2Pix generator), ``"autoencoder"`` or ``"unknown"``.
    """
    path = Path(checkpoint_path)
    stat = path.stat()
    return _checkpoint_model_family_cached(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def checkpoint_uses_hints(checkpoint_path) -> bool:
    """True when a checkpoint accepts color hints (HintUNet or HintDDColor)."""
    try:
        if generator_input_channels(checkpoint_path) == 7:
            return True
        return checkpoint_model_family(checkpoint_path) == "hintddcolor"
    except Exception:
        return False


def load_autoencoder_state_dict(checkpoint_path) -> dict:
    """Load weights from an Autoencoder checkpoint."""
    ckpt = load_checkpoint_file(checkpoint_path, "cpu")
    return extract_state_dict(ckpt, ("model_state_dict", "autoencoder", "state_dict"))


def save_checkpoint(path, **payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def backup_checkpoint(path, timestamp: str | None = None) -> Path | None:
    """Copy an existing final checkpoint into ``_backups/`` before overwriting.

    Training always writes to the standard final names (for compatibility with
    the notebooks), so a new Quick test would otherwise silently replace a
    real trained checkpoint. ``list_checkpoints`` ignores ``_backups``.
    """
    path = Path(path)
    if not path.is_file():
        return None
    stamp = timestamp or time.strftime("%Y%m%d_%H%M%S")
    backup_dir = path.parent / "_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    candidate = backup_dir / f"{path.stem}_backup_{stamp}{path.suffix}"
    counter = 1
    while candidate.exists():
        candidate = backup_dir / f"{path.stem}_backup_{stamp}_{counter}{path.suffix}"
        counter += 1
    shutil.copy2(path, candidate)
    return candidate


def save_autoencoder_checkpoint(path, model, optimizer=None, epoch=None, loss=None, config=None) -> Path:
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "loss": loss,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if config is not None:
        payload["config"] = config
    return save_checkpoint(path, **payload)


def save_pretrain_checkpoint(path, generator, optimizer=None, epoch=None, loss=None, config=None) -> Path:
    payload = {
        "epoch": epoch,
        "model_state_dict": generator.state_dict(),
        "loss": loss,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if config is not None:
        payload["config"] = config
    return save_checkpoint(path, **payload)


def save_pix2pix_checkpoint(
    path,
    generator,
    discriminator,
    optimizer_G,
    optimizer_D,
    epoch=None,
    history=None,
    config=None,
) -> Path:
    payload = {
        "epoch": epoch,
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),
        "optimizer_G": optimizer_G.state_dict(),
        "optimizer_D": optimizer_D.state_dict(),
        "history": history or {},
    }
    if config is not None:
        payload["config"] = config
    return save_checkpoint(path, **payload)


def checkpoint_kind(path) -> str:
    """Best-effort model kind from standard checkpoint names/folders."""
    path = Path(path)
    name = path.name.lower()
    parent = path.parent.name.lower()
    if "autoencoder" in name or parent == "checkpoints_autoencoder":
        return "autoencoder"
    if any(token in name for token in ("pix2pix", "pretrain", "pretrained_generator", "manga_colorizer")) or parent == "checkpoints":
        return "pix2pix"
    return "unknown"


def list_checkpoints(root=PROJECT_ROOT) -> list[dict]:
    """List all .pth/.pt/.ckpt checkpoints under the project's checkpoint folders."""
    root = Path(root)
    entries: list[dict] = []
    seen: set[Path] = set()
    for folder in (root / "checkpoints", root / "checkpoints_autoencoder"):
        if not folder.exists():
            continue
        for file in folder.rglob("*"):
            if not file.is_file() or file.suffix.lower() not in CHECKPOINT_EXTENSIONS:
                continue
            rel_parents = file.relative_to(folder).parts[:-1]
            if any(part.startswith(("_", ".")) for part in rel_parents):
                # Auto-backups and hidden folders are only loaded manually.
                continue
            resolved = file.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            stat = file.stat()
            entries.append(
                {
                    "path": file,
                    "rel_path": str(file.relative_to(root)),
                    "name": file.name,
                    "kind": checkpoint_kind(file),
                    "size_mb": stat.st_size / (1024 ** 2),
                    "modified": stat.st_mtime,
                    "modified_str": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
                }
            )
    entries.sort(key=lambda item: item["modified"], reverse=True)
    return entries


def checkpoints_for_kind(kind: str, root=PROJECT_ROOT) -> list[dict]:
    return [item for item in list_checkpoints(root) if item["kind"] in (kind, "unknown")]
