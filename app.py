"""Manga Colorization Studio — local Streamlit app.

Run with:
    streamlit run app.py
or double-click run_app.bat on Windows.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from manga_app.config import (
    APP_EVAL_DIR,
    APP_INFERENCE_DIR,
    APP_TRAIN_DIR,
    AUTOENCODER_CHECKPOINT_DIR,
    AUTOENCODER_EPOCHS,
    AUTOENCODER_OUTPUT_DIR,
    CHECKPOINT_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CACHE_SIZE,
    DEFAULT_EVAL_BATCHES,
    DEFAULT_EVAL_CACHE_SIZE,
    DEFAULT_SEED,
    DEFAULT_EVAL_SEED,
    GAN_EPOCHS,
    HF_DATASET,
    IMAGE_SIZE,
    LAMBDA_GAN,
    LAMBDA_PIXEL,
    LR_AE,
    LR_D,
    LR_G,
    OUTPUT_DIR,
    PRETRAIN_EPOCHS,
    PROJECT_ROOT,
    VGG_WEIGHT,
    device_label,
    ensure_directories,
    get_device,
)
from manga_app.data import build_dataset, make_loader
from manga_app.imaging import (
    colorize_pil,
    make_sample_grid,
    save_history_plot,
    save_pil,
    strokes_to_hint_image,
)
from manga_app.inference import load_model_for_inference, model_summary
from manga_app.models import Autoencoder, PatchGANDiscriminator, UNet, count_parameters
from manga_app.training import (
    VGGPerceptualLoss,
    backup_checkpoint,
    checkpoint_model_family,
    checkpoint_uses_hints,
    checkpoints_for_kind,
    evaluate,
    list_checkpoints,
    save_autoencoder_checkpoint,
    save_pix2pix_checkpoint,
    save_pretrain_checkpoint,
    train_autoencoder_epoch,
    train_gan_epoch,
    train_pretrain_epoch,
)

st.set_page_config(page_title="Manga Colorization Studio", page_icon="🎨", layout="wide")
ensure_directories()

# Local Streamlit custom component: HTML canvas for painting optional color hints.
_hint_canvas_component = components.declare_component(
    "manga_hint_canvas",
    path=str(PROJECT_ROOT / "manga_app" / "hint_canvas"),
)

SOURCE_ROWS_API = "HF rows API (fast)"
SOURCE_STREAMING = "HF streaming (like the notebook)"
DATA_SOURCE_OPTIONS = [SOURCE_ROWS_API, SOURCE_STREAMING]
SOURCE_HELP = (
    "The rows API fetches small JSON pages and images directly from the Hugging Face "
    "datasets-server, so it is ready in seconds. Streaming uses the same "
    "`load_dataset(..., streaming=True)` call as the notebook, but the first sample waits "
    "for the first parquet shard (~500 MB) to download."
)


def _source_key(label: str) -> str:
    return "rows_api" if label == SOURCE_ROWS_API else "streaming"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _rel(path) -> str:
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except Exception:
        return str(path)


def _image_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _load_uploaded_image(uploaded) -> Image.Image:
    image = Image.open(uploaded)
    image.load()
    return image.convert("RGB")


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _choose_checkpoint(kind: str, label: str, key: str):
    """Checkpoint selector: dropdown of project checkpoints + optional manual path."""
    entries = checkpoints_for_kind(kind)
    chosen = None
    if entries:
        labels = [
            f"{item['rel_path']}  ({item['size_mb']:.1f} MB · {item['modified_str']})"
            for item in entries
        ]
        choice = st.selectbox(label, labels, key=key)
        if choice:
            chosen = entries[labels.index(choice)]["path"]
    else:
        target = CHECKPOINT_DIR if kind == "pix2pix" else AUTOENCODER_CHECKPOINT_DIR
        st.caption(f"No checkpoint yet. Run training first or place a `.pth` file in `{target}`.")

    with st.expander("Or enter a checkpoint path manually", expanded=not entries):
        default_dir = CHECKPOINT_DIR if kind == "pix2pix" else AUTOENCODER_CHECKPOINT_DIR
        manual = st.text_input(
            "Checkpoint file path",
            value="",
            key=f"{key}_manual",
            placeholder=str(default_dir / "model.pth"),
        )
        if manual.strip():
            chosen = Path(manual.strip().strip('"'))
    return chosen


def _show_checkpoint_selector_missing():
    st.info("Select a valid checkpoint first (or train a model from the 🚀 Train tab).")


def _display_model_label(kind: str, path) -> str:
    """Human-readable model name for a selected checkpoint."""
    if kind == "autoencoder":
        return "Autoencoder Baseline"
    family = checkpoint_model_family(path)
    if family == "hintddcolor":
        return "HintDDColor (DDColor-artistic, hint-guided)"
    if family == "hintunet" or checkpoint_uses_hints(path):
        return "Pix2Pix (UNet, hint-guided)"
    return "Pix2Pix (UNet)"


# ---------------------------------------------------------------------------
# Sidebar status
# ---------------------------------------------------------------------------

device = get_device()

with st.sidebar:
    st.header("⚙️ System Status")
    st.write(f"**Device:** {device_label(device)}")
    st.write(f"**PyTorch:** `{torch.__version__}`")
    st.write("**Libraries:**")
    for module, label in (
        ("streamlit", "Streamlit"),
        ("PIL", "Pillow"),
        ("datasets", "datasets (training/evaluation)"),
        ("torchvision", "torchvision (VGG19)"),
        ("huggingface_hub", "huggingface_hub"),
    ):
        icon = "✅" if _has_module(module) else "❌"
        st.write(f"{icon} {label}")

    if device.type == "cpu":
        st.warning(
            "No GPU on this machine. Full training on CPU is very slow — "
            "use **Quick test** or a small `max_batches`, or run training on a Kaggle/Colab GPU."
        )

    st.divider()
    st.caption("Dataset: [MichaelP84/manga-colorization-dataset]"
               "(https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset)")
    st.caption("Images and checkpoints are saved inside the project folder.")
    quick_ckpts = len(list_checkpoints())
    st.caption(f"Available checkpoints: **{quick_ckpts}**")


# ---------------------------------------------------------------------------
# Training runner (used by the Train tab)
# ---------------------------------------------------------------------------

def _run_training(model_kind: str, cfg: dict) -> None:
    device_now = get_device()
    ts = time.strftime("%Y%m%d_%H%M%S")
    max_batches = cfg["max_batches"] or None

    if cfg["cache_size"] < cfg["batch_size"]:
        st.error("`CACHE_SIZE` must be greater than or equal to `BATCH_SIZE`.")
        return
    if device_now.type == "cpu":
        st.warning("Training is running on CPU and may take a long time. Quick test or a GPU is recommended.")

    source_label = SOURCE_ROWS_API if cfg.get("source") == "rows_api" else SOURCE_STREAMING
    st.info(
        f"Dataset: `{cfg['dataset']}` · Source: **{source_label}** · "
        f"Device: **{device_label(device_now)}** · "
        f"Image size: {cfg['image_size']} · Cache: {cfg['cache_size']}"
    )

    cache_progress = st.progress(0.0, text="Preparing the dataset cache...")
    last_cache = {"filled": -1, "target": cfg["cache_size"]}

    def on_cache(filled, target, skipped):
        last_cache["filled"] = filled
        last_cache["target"] = target
        note = f" — skipped {skipped}" if skipped else ""
        cache_progress.progress(
            min(1.0, filled / max(target, 1)),
            text=f"Preparing cache: {filled}/{target}{note}",
        )

    try:
        dataset = build_dataset(
            dataset_name=cfg["dataset"],
            image_size=cfg["image_size"],
            cache_size=cfg["cache_size"],
            seed=cfg["seed"],
            progress_callback=on_cache,
            source=cfg.get("source", "streaming"),
        )
    except Exception as exc:
        cache_progress.empty()
        st.error(f"Failed to prepare the dataset: {type(exc).__name__}: {exc}")
        st.code("pip install -r requirements-app.txt")
        return

    cache_progress.progress(1.0, text=f"✅ Cache ready: {len(dataset)} images")
    if len(dataset) < 2:
        st.error("The cache has fewer than two images — increase `CACHE_SIZE`.")
        return

    train_loader = make_loader(dataset, batch_size=cfg["batch_size"], shuffle=True, device=device_now)
    if len(train_loader) == 0:
        st.error("Not enough batches for training — increase `CACHE_SIZE` or reduce `BATCH_SIZE`.")
        return

    sample_bw, sample_color = next(iter(train_loader))
    sample_bw = sample_bw[:3].detach().cpu()
    sample_color = sample_color[:3].detach().cpu()

    st.success(f"Dataset ready: {len(dataset)} images · {len(train_loader)} batches/epoch.")

    # Preserve an existing final checkpoint (e.g. the real Kaggle one) before
    # a new run overwrites the standard filename.
    final_target = (
        CHECKPOINT_DIR / "manga_colorizer_pix2pix_final.pth"
        if model_kind == "pix2pix"
        else AUTOENCODER_CHECKPOINT_DIR / "autoencoder_final.pth"
    )
    try:
        backup_path = backup_checkpoint(final_target, ts)
    except Exception as exc:
        st.error(f"Could not back up the current checkpoint: {type(exc).__name__}: {exc}")
        return

    epoch_progress = st.progress(0.0, text="Waiting for training to start...")
    batch_progress = st.progress(0.0, text="Batch 0/0")
    chart_placeholder = st.empty()
    sample_placeholder = st.empty()
    log_placeholder = st.empty()
    logs: list[str] = []

    def show_logs():
        log_placeholder.code("\n".join(logs[-16:]))

    def refresh_cache(label: str):
        if not cfg["refresh_cache"]:
            return
        cache_progress.progress(0.0, text=f"Refreshing the cache after {label}...")
        last_cache["filled"] = -1
        dataset.fill_cache(verbose=False)
        cache_progress.progress(1.0, text=f"✅ Cache refreshed: {len(dataset)} images")

    def update_sample(model, caption: str, path: Path):
        grid = make_sample_grid(
            model,
            sample_bw,
            sample_color,
            device_now,
            max_items=min(3, int(sample_bw.shape[0])),
        )
        save_pil(grid, path)
        sample_placeholder.image(grid, caption=caption, width="stretch")

    try:
        if model_kind == "autoencoder":
            model = Autoencoder().to(device_now)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
            criterion = nn.L1Loss()
            train_losses: list[float] = []
            epochs = int(cfg["epochs"])

            logs.append(f"Model: Autoencoder | {count_parameters(model):,} parameters")
            logs.append(f"Epochs: {epochs} | LR: {cfg['lr']} | Max batches: {max_batches or 'all'}")
            if backup_path:
                logs.append(f"Backup of previous final checkpoint: {_rel(backup_path)}")
            show_logs()

            for epoch in range(epochs):
                epoch_progress.progress(
                    epoch / epochs,
                    text=f"Epoch {epoch + 1}/{epochs} — Autoencoder training",
                )
                batch_progress.progress(0.0, text="Batch 0/0")

                def on_batch(batch_idx, total, info):
                    batch_progress.progress(
                        min(1.0, batch_idx / max(total, 1)),
                        text=f"Batch {batch_idx}/{total} — L1: {info['loss']:.4f}",
                    )

                loss = train_autoencoder_epoch(
                    model,
                    train_loader,
                    optimizer,
                    criterion,
                    device_now,
                    max_batches=max_batches,
                    on_batch=on_batch,
                )
                train_losses.append(loss)
                logs.append(f"Epoch {epoch + 1}/{epochs} — L1 loss: {loss:.4f}")

                if (epoch + 1) % 2 == 0:
                    ckpt_path = save_autoencoder_checkpoint(
                        AUTOENCODER_CHECKPOINT_DIR / f"autoencoder_epoch_{epoch + 1}.pth",
                        model,
                        optimizer,
                        epoch=epoch + 1,
                        loss=loss,
                        config=cfg,
                    )
                    logs.append(f"Checkpoint saved: {_rel(ckpt_path)}")

                show_logs()
                chart_placeholder.line_chart({"L1 loss": train_losses})
                update_sample(
                    model,
                    f"Epoch {epoch + 1} — B&W input / Autoencoder output / Ground truth",
                    APP_TRAIN_DIR / f"autoencoder_epoch_{epoch + 1:02d}.png",
                )
                epoch_progress.progress(
                    (epoch + 1) / epochs,
                    text=f"Epoch {epoch + 1}/{epochs} done",
                )
                if epoch < epochs - 1:
                    refresh_cache(f"epoch {epoch + 1}")

            final_path = save_autoencoder_checkpoint(
                AUTOENCODER_CHECKPOINT_DIR / "autoencoder_final.pth",
                model,
                optimizer,
                epoch=epochs,
                loss=train_losses[-1] if train_losses else None,
                config=cfg,
            )
            logs.append(f"Final checkpoint: {_rel(final_path)}")
            show_logs()
            history_path = _write_json(
                APP_TRAIN_DIR / f"autoencoder_history_{ts}.json",
                {
                    "model_type": "Autoencoder",
                    "date": ts,
                    "config": cfg,
                    "train_loss": train_losses,
                    "checkpoint": _rel(final_path),
                },
            )
            backup_note = f"\n\n🗂️ Backup: `{_rel(backup_path)}`" if backup_path else ""
            st.success(
                f"Autoencoder training complete ✅\n\n"
                f"Checkpoint: `{_rel(final_path)}` · History: `{_rel(history_path)}`"
                f"{backup_note}"
            )

        else:  # Pix2Pix
            if float(cfg["vgg_weight"]) > 0:
                logs.append("Setting up VGG19 perceptual loss (the first run may download the weights)...")
                show_logs()
                perceptual = VGGPerceptualLoss(device_now)
            else:
                perceptual = None
                logs.append("VGG_WEIGHT = 0 → Stage 1 without VGG19 (L1 only).")
                show_logs()
            generator = UNet().to(device_now)
            discriminator = PatchGANDiscriminator(in_channels=6).to(device_now)
            optimizer_G = torch.optim.Adam(generator.parameters(), lr=cfg["lr_g"], betas=(0.5, 0.999))
            optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=cfg["lr_d"], betas=(0.5, 0.999))
            criterion_pixel = nn.L1Loss()
            criterion_GAN = nn.MSELoss()

            pretrain_epochs = int(cfg["pretrain_epochs"])
            gan_epochs = int(cfg["gan_epochs"])
            total_epochs = max(1, pretrain_epochs + gan_epochs)
            done_epochs = 0

            logs.append(
                f"UNet: {count_parameters(generator):,} params | "
                f"PatchGAN: {count_parameters(discriminator):,} params"
            )
            logs.append(
                f"Stage 1: {pretrain_epochs} epochs | Stage 2: {gan_epochs} epochs | "
                f"Max batches: {max_batches or 'all'}"
            )
            show_logs()

            pretrain_losses: list[float] = []
            pretrain_details: list[dict] = []
            if pretrain_epochs > 0:
                logs.append("🚀 Stage 1 — Generator pretraining (L1 + VGG19)")
                show_logs()
                for epoch in range(pretrain_epochs):
                    epoch_progress.progress(
                        done_epochs / total_epochs,
                        text=f"Stage 1 — Epoch {epoch + 1}/{pretrain_epochs}",
                    )
                    batch_progress.progress(0.0, text="Batch 0/0")

                    def on_batch(batch_idx, total, info):
                        batch_progress.progress(
                            min(1.0, batch_idx / max(total, 1)),
                            text=(
                                f"Batch {batch_idx}/{total} — total: {info['total']:.4f} · "
                                f"L1: {info['l1']:.4f} · VGG: {info['vgg']:.4f}"
                            ),
                        )

                    result = train_pretrain_epoch(
                        generator,
                        train_loader,
                        optimizer_G,
                        criterion_pixel,
                        perceptual,
                        device_now,
                        vgg_weight=cfg["vgg_weight"],
                        max_batches=max_batches,
                        on_batch=on_batch,
                    )
                    pretrain_losses.append(result["total"])
                    pretrain_details.append(result)
                    logs.append(
                        f"[Stage 1] Epoch {epoch + 1}/{pretrain_epochs} — "
                        f"total: {result['total']:.4f} | L1: {result['l1']:.4f} | VGG: {result['vgg']:.4f}"
                    )

                    if (epoch + 1) % 2 == 0:
                        ckpt_path = save_pretrain_checkpoint(
                            CHECKPOINT_DIR / f"pretrain_epoch_{epoch + 1}.pth",
                            generator,
                            optimizer_G,
                            epoch=epoch + 1,
                            loss=result["total"],
                            config=cfg,
                        )
                        logs.append(f"Checkpoint saved: {_rel(ckpt_path)}")

                    show_logs()
                    chart_placeholder.line_chart({"Pretrain total loss": pretrain_losses})
                    update_sample(
                        generator,
                        f"Stage 1 epoch {epoch + 1} — B&W / Pix2Pix output / Ground truth",
                        APP_TRAIN_DIR / f"pretrain_epoch_{epoch + 1:02d}.png",
                    )
                    done_epochs += 1
                    epoch_progress.progress(
                        done_epochs / total_epochs,
                        text=f"Stage 1 epoch {epoch + 1}/{pretrain_epochs} done",
                    )
                    if done_epochs < total_epochs:
                        refresh_cache(f"Stage 1 epoch {epoch + 1}")

            pretrain_ckpt = save_pretrain_checkpoint(
                CHECKPOINT_DIR / "pretrained_generator.pth",
                generator,
                optimizer_G,
                epoch=pretrain_epochs,
                loss=pretrain_losses[-1] if pretrain_losses else None,
                config=cfg,
            )
            logs.append(f"Stage 1 checkpoint: {_rel(pretrain_ckpt)}")
            show_logs()

            history = {"g_gan": [], "g_l1": [], "g_total": [], "d": []}
            if gan_epochs > 0:
                logs.append("🚀 Stage 2 — Pix2Pix GAN fine-tuning")
                show_logs()
                for epoch in range(gan_epochs):
                    epoch_progress.progress(
                        done_epochs / total_epochs,
                        text=f"Stage 2 — Epoch {epoch + 1}/{gan_epochs}",
                    )
                    batch_progress.progress(0.0, text="Batch 0/0")

                    def on_gan_batch(batch_idx, total, info):
                        batch_progress.progress(
                            min(1.0, batch_idx / max(total, 1)),
                            text=(
                                f"Batch {batch_idx}/{total} — G_GAN: {info['g_gan']:.4f} · "
                                f"G_L1: {info['g_l1']:.4f} · D: {info['d']:.4f}"
                            ),
                        )

                    losses = train_gan_epoch(
                        generator,
                        discriminator,
                        train_loader,
                        device_now,
                        optimizer_G,
                        optimizer_D,
                        criterion_GAN,
                        criterion_pixel,
                        lambda_pixel=cfg["lambda_pixel"],
                        lambda_gan=cfg["lambda_gan"],
                        max_batches=max_batches,
                        on_batch=on_gan_batch,
                    )
                    for key in history:
                        history[key].append(losses[key])

                    logs.append(
                        f"[Stage 2] Epoch {epoch + 1}/{gan_epochs} — "
                        f"G_GAN: {losses['g_gan']:.4f} | G_L1: {losses['g_l1']:.4f} | "
                        f"G_Total: {losses['g_total']:.4f} | D: {losses['d']:.4f}"
                    )

                    if (epoch + 1) % 2 == 0:
                        ckpt_path = save_pix2pix_checkpoint(
                            CHECKPOINT_DIR / f"pix2pix_epoch_{epoch + 1}.pth",
                            generator,
                            discriminator,
                            optimizer_G,
                            optimizer_D,
                            epoch=epoch + 1,
                            history=history,
                            config=cfg,
                        )
                        logs.append(f"Checkpoint saved: {_rel(ckpt_path)}")

                    show_logs()
                    chart_placeholder.line_chart(history)
                    save_history_plot(history, OUTPUT_DIR / "loss_plots" / "loss_plot_final.png")
                    update_sample(
                        generator,
                        f"Stage 2 epoch {epoch + 1} — B&W / Pix2Pix output / Ground truth",
                        APP_TRAIN_DIR / f"pix2pix_epoch_{epoch + 1:02d}.png",
                    )
                    done_epochs += 1
                    epoch_progress.progress(
                        done_epochs / total_epochs,
                        text=f"Stage 2 epoch {epoch + 1}/{gan_epochs} done",
                    )
                    if done_epochs < total_epochs:
                        refresh_cache(f"Stage 2 epoch {epoch + 1}")

            final_path = save_pix2pix_checkpoint(
                CHECKPOINT_DIR / "manga_colorizer_pix2pix_final.pth",
                generator,
                discriminator,
                optimizer_G,
                optimizer_D,
                epoch=gan_epochs,
                history=history,
                config=cfg,
            )
            logs.append(f"Final checkpoint: {_rel(final_path)}")
            show_logs()
            history_path = _write_json(
                APP_TRAIN_DIR / f"pix2pix_history_{ts}.json",
                {
                    "model_type": "Pix2Pix_GAN",
                    "date": ts,
                    "config": cfg,
                    "pretrain_loss": pretrain_losses,
                    "pretrain_details": pretrain_details,
                    "gan_history": history,
                    "checkpoint": _rel(final_path),
                },
            )
            backup_note = f"\n\n🗂️ Backup: `{_rel(backup_path)}`" if backup_path else ""
            st.success(
                f"Pix2Pix training complete ✅\n\n"
                f"Checkpoint: `{_rel(final_path)}` · History: `{_rel(history_path)}`"
                f"{backup_note}"
            )
    except Exception as exc:
        st.error(f"An error occurred during training: {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

st.title("🎨 Manga Colorization Studio")
st.caption(
    "Colorize manga pages with Pix2Pix, HintUNet, HintDDColor (DDColor-artistic) or the Autoencoder Baseline, "
    "train Pix2Pix or the Autoencoder, evaluate results and compare models — all from one place."
)

tab_color, tab_train, tab_eval, tab_results = st.tabs(
    ["🎨 Colorize", "🚀 Train", "📊 Evaluate & Compare", "📁 Results & Checkpoints"]
)


# ------------------------------- Colorize ----------------------------------
with tab_color:
    st.subheader("🎨 Colorize a Manga Page")
    st.caption(
        "Upload an image (B&W or any image) and choose the checkpoint you want to try. "
        "For crisp manga line art, the final output keeps the input's LAB luminance and takes the model's color channels. "
        "Hint-guided checkpoints — Pix2Pix HintUNet and HintDDColor (DDColor-artistic) — are auto-detected from the "
        "checkpoint and also accept optional painted color hints. Evaluation metrics still use raw model outputs."
    )

    color_mode = st.radio(
        "Model",
        ["Pix2Pix (UNet)", "Autoencoder Baseline", "Compare Both"],
        horizontal=True,
        key="color_mode",
        help="'Pix2Pix (UNet)' also lists HintUNet and HintDDColor checkpoints; they are detected automatically.",
    )

    selected_color_paths: dict[str, Path] = {}
    selector_cols = st.columns(2)
    with selector_cols[0]:
        if color_mode in ("Pix2Pix (UNet)", "Compare Both"):
            pix_path = _choose_checkpoint("pix2pix", "Pix2Pix checkpoint", "color_ckpt_pix2pix")
            if pix_path:
                selected_color_paths["pix2pix"] = pix_path
    with selector_cols[1]:
        if color_mode in ("Autoencoder Baseline", "Compare Both"):
            ae_path = _choose_checkpoint("autoencoder", "Autoencoder checkpoint", "color_ckpt_autoencoder")
            if ae_path:
                selected_color_paths["autoencoder"] = ae_path

    pix_model_label = (
        _display_model_label("pix2pix", selected_color_paths["pix2pix"])
        if "pix2pix" in selected_color_paths
        else ""
    )
    color_tta = st.checkbox(
        "Flip TTA for HintDDColor (slower, slightly better)",
        value=True,
        key="color_tta",
        help="Averages the color prediction with a horizontally flipped pass. Applies only to HintDDColor checkpoints; "
        "other architectures ignore it.",
    )

    uploaded = st.file_uploader(
        "Upload manga image",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        key="color_upload",
    )
    ready = bool(selected_color_paths) and all(selected_color_paths.values())
    if not ready:
        _show_checkpoint_selector_missing()

    # Hint canvas: shown only when the selected Pix2Pix checkpoint expects hints.
    hint_strokes: list[dict] = []
    hint_image_id: str | None = None
    pix_uses_hints = bool(
        "pix2pix" in selected_color_paths
        and checkpoint_uses_hints(selected_color_paths["pix2pix"])
    )
    if uploaded is not None and pix_uses_hints:
        try:
            hint_source = _load_uploaded_image(uploaded)
            hint_image_id = hashlib.sha1(uploaded.getvalue()).hexdigest()[:16]
            hint_preview = hint_source.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
            preview_buffer = io.BytesIO()
            hint_preview.save(preview_buffer, format="PNG")
            hint_data_url = "data:image/png;base64," + base64.b64encode(
                preview_buffer.getvalue()
            ).decode("ascii")

            st.markdown("#### 🖌️ Optional color hints")
            st.caption(
                "This is a hint-guided checkpoint. Paint a few dabs in the colors you want "
                "(for example hair, clothing or a background) and the model spreads them over the "
                "matching regions. Leave the canvas empty for automatic colorization."
            )
            hint_cols = st.columns([1, 1, 2])
            with hint_cols[0]:
                hint_color = st.color_picker("Hint color", "#ff7a00", key="hint_color")
            with hint_cols[1]:
                hint_radius_pct = st.slider(
                    "Brush size (% of width)",
                    min_value=1.0,
                    max_value=10.0,
                    value=4.0,
                    step=0.5,
                    key="hint_brush_size",
                )
            hint_value = _hint_canvas_component(
                image=hint_data_url,
                image_id=hint_image_id,
                brush_radius=float(hint_radius_pct) / 100.0,
                color=hint_color,
                key="hint_canvas",
                default=None,
            )
            if isinstance(hint_value, dict) and hint_value.get("image_id") == hint_image_id:
                hint_strokes = list(hint_value.get("strokes") or [])
            stroke_count = len(hint_strokes)
            if stroke_count:
                st.caption(
                    f"Hint strokes painted: **{stroke_count}** — "
                    + (
                        f"{pix_model_label} will follow the hints; the Autoencoder ignores them."
                        if color_mode == "Compare Both"
                        else f"{pix_model_label} will follow these hints."
                    )
                )
            else:
                st.caption("Hint strokes painted: **0** — automatic mode (no hints).")
        except Exception as exc:
            st.warning(f"Could not prepare the hint canvas: {type(exc).__name__}: {exc}")

    run_color = st.button(
        "🎨 Colorize Image",
        type="primary",
        key="color_run",
        disabled=(uploaded is None or not ready),
    )

    if run_color and uploaded is not None and ready:
        try:
            image = _load_uploaded_image(uploaded)
            ts = time.strftime("%Y%m%d_%H%M%S")
            hint_map = (
                strokes_to_hint_image(hint_strokes, IMAGE_SIZE)
                if (hint_strokes and pix_uses_hints)
                else None
            )
            hint_note = (
                f" + {len(hint_strokes)} painted hint(s)" if hint_map is not None else " (automatic, no hints)"
            )

            if color_mode == "Compare Both":
                st.markdown("#### Comparison")
                cols = st.columns(3)
                with cols[0]:
                    st.image(
                        image.convert("L").convert("RGB"),
                        caption="Input (B&W)",
                        width="stretch",
                    )
                labels = {
                    "pix2pix": pix_model_label,
                    "autoencoder": "Autoencoder Baseline",
                }
                for col, kind in zip(cols[1:], ["pix2pix", "autoencoder"]):
                    model = load_model_for_inference(kind, selected_color_paths[kind], device)
                    kind_hint_map = hint_map if kind == "pix2pix" else None
                    _, output = colorize_pil(
                        image, model, device, image_size=IMAGE_SIZE,
                        hint_map=kind_hint_map, tta=color_tta,
                    )
                    out_path = save_pil(output, APP_INFERENCE_DIR / f"{kind}_{ts}.png")
                    caption = f"{labels[kind]} — {model_summary(model)}"
                    if kind == "pix2pix" and pix_uses_hints:
                        caption += hint_note
                    with col:
                        st.image(
                            output,
                            caption=caption,
                            width="stretch",
                        )
                        st.download_button(
                            f"⬇️ Download {labels[kind]} result",
                            data=_image_bytes(output),
                            file_name=f"colorized_{kind}_{ts}.png",
                            mime="image/png",
                            key=f"download_{kind}_{ts}",
                        )
                    st.caption(f"Saved: `{_rel(out_path)}`")
            else:
                kind = "pix2pix" if color_mode == "Pix2Pix (UNet)" else "autoencoder"
                label = pix_model_label if kind == "pix2pix" else "Autoencoder Baseline"
                model = load_model_for_inference(kind, selected_color_paths[kind], device)
                kind_hint_map = hint_map if kind == "pix2pix" else None
                input_preview, output = colorize_pil(
                    image, model, device, image_size=IMAGE_SIZE,
                    hint_map=kind_hint_map, tta=color_tta,
                )
                out_path = save_pil(output, APP_INFERENCE_DIR / f"{kind}_{ts}.png")
                st.markdown(f"#### Result — {label}")
                cols = st.columns(2)
                with cols[0]:
                    st.image(input_preview, caption="Input (B&W)", width="stretch")
                with cols[1]:
                    guided_caption = f"AI Colorized — {model_summary(model)}"
                    if kind == "pix2pix" and pix_uses_hints:
                        guided_caption += hint_note
                    st.image(
                        output,
                        caption=guided_caption,
                        width="stretch",
                    )
                st.download_button(
                    "⬇️ Download Colorized PNG",
                    data=_image_bytes(output),
                    file_name=f"colorized_{kind}_{ts}.png",
                    mime="image/png",
                    key=f"download_{kind}_{ts}",
                )
                st.caption(f"Saved: `{_rel(out_path)}`")
        except Exception as exc:
            st.error(f"Colorization failed: {type(exc).__name__}: {exc}")


# -------------------------------- Train ------------------------------------
with tab_train:
    st.subheader("🚀 Train a New Model")
    st.caption(
        "Training uses the same architecture and settings as the notebooks. "
        "Checkpoints are saved to `checkpoints/` and `checkpoints_autoencoder/`. "
        "The strongest model, HintDDColor (fine-tuned DDColor-artistic), is trained on a Kaggle GPU — "
        "download `manga_colorizer_hintddcolor_best.pt` into `checkpoints/` to use it in the Colorize and Evaluate tabs."
    )

    train_model_label = st.radio(
        "Model",
        ["Pix2Pix (UNet + PatchGAN)", "Autoencoder Baseline (L1)"],
        horizontal=True,
        key="train_model_choice",
    )
    train_model_kind = "pix2pix" if train_model_label.startswith("Pix2Pix") else "autoencoder"

    preset = st.radio(
        "Preset",
        ["Quick test (fast)", "Notebook settings (Full)"],
        horizontal=True,
        key="train_preset",
    )
    quick = preset.startswith("Quick")

    source_label = st.radio(
        "Dataset source",
        DATA_SOURCE_OPTIONS,
        index=0 if quick else 1,
        horizontal=True,
        key=f"train_source_{'quick' if quick else 'full'}",
        help=SOURCE_HELP,
    )
    dataset_source = _source_key(source_label)

    with st.form("train_form"):
        if train_model_kind == "pix2pix":
            if quick:
                d_pre, d_gan, d_batch, d_cache, d_max, d_vgg = 1, 1, 2, 8, 1, 0.0
            else:
                d_pre, d_gan, d_batch, d_cache, d_max, d_vgg = (
                    PRETRAIN_EPOCHS, GAN_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_CACHE_SIZE, 0, VGG_WEIGHT
                )
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                pretrain_epochs = st.number_input(
                    "Pretrain epochs (Stage 1)", min_value=0, max_value=200, value=d_pre, step=1
                )
            with col2:
                gan_epochs = st.number_input(
                    "Pix2Pix epochs (Stage 2)", min_value=0, max_value=200, value=d_gan, step=1
                )
            with col3:
                lr_g = st.number_input(
                    "LR_G", min_value=1e-5, max_value=1e-2, value=LR_G, step=1e-5, format="%.5f"
                )
            with col4:
                lr_d = st.number_input(
                    "LR_D", min_value=1e-5, max_value=1e-2, value=LR_D, step=1e-5, format="%.5f"
                )

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                lambda_pixel = st.number_input(
                    "LAMBDA_PIXEL (L1 weight)", min_value=0.0, max_value=1000.0,
                    value=LAMBDA_PIXEL, step=10.0
                )
            with col2:
                lambda_gan = st.number_input(
                    "LAMBDA_GAN", min_value=0.0, max_value=100.0, value=LAMBDA_GAN, step=0.1
                )
            with col3:
                vgg_weight = st.number_input(
                    "VGG_WEIGHT", min_value=0.0, max_value=5.0, value=d_vgg, step=0.01
                )
            with col4:
                batch_size = st.number_input(
                    "Batch size", min_value=2, max_value=128, value=d_batch, step=1
                )

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                cache_size = st.number_input(
                    "RAM cache size", min_value=2, max_value=20000, value=d_cache, step=10
                )
            with col2:
                max_batches = st.number_input(
                    "Max batches / epoch (0 = all)", min_value=0, max_value=10000, value=d_max, step=1,
                    help="On CPU, keep this small (e.g. 1-3) so the run finishes quickly.",
                )
            with col3:
                seed = st.number_input("Seed", min_value=0, max_value=999999, value=DEFAULT_SEED, step=1)
            with col4:
                refresh_cache = st.checkbox(
                    "Refresh cache every epoch",
                    value=not quick,
                    help="Fetches new images from the dataset after each epoch. Turn off for Quick test.",
                )

            if quick:
                vgg_note = (
                    "Quick test: VGG_WEIGHT = 0.0 (skips downloading the ~550 MB VGG19 weights) — "
                    "a fast smoke test, not a full training run."
                )
            else:
                vgg_note = (
                    "Stage 1 uses VGG19 perceptual loss (the first run may download the VGG19 weights) "
                    "— same epochs, batch and VGG weight as the notebook; cache size is configurable here. "
                    "The flagship full-dataset run (30 + 8 epochs, 1,000 held-out validation pairs) is in manga_colorization.ipynb."
                )
            st.caption(f"Fixed image size: {IMAGE_SIZE}×{IMAGE_SIZE}. {vgg_note}")
            submitted = st.form_submit_button("🚀 Start Pix2Pix Training", type="primary")
            if submitted:
                cfg = {
                    "dataset": HF_DATASET,
                    "image_size": IMAGE_SIZE,
                    "batch_size": int(batch_size),
                    "cache_size": int(cache_size),
                    "seed": int(seed),
                    "source": dataset_source,
                    "pretrain_epochs": int(pretrain_epochs),
                    "gan_epochs": int(gan_epochs),
                    "lr_g": float(lr_g),
                    "lr_d": float(lr_d),
                    "lambda_pixel": float(lambda_pixel),
                    "lambda_gan": float(lambda_gan),
                    "vgg_weight": float(vgg_weight),
                    "max_batches": int(max_batches),
                    "refresh_cache": bool(refresh_cache),
                }
                _run_training("pix2pix", cfg)
        else:
            if quick:
                d_epochs, d_batch, d_cache, d_max = 2, 4, 16, 2
            else:
                d_epochs, d_batch, d_cache, d_max = (
                    AUTOENCODER_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_CACHE_SIZE, 0
                )
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                epochs = st.number_input(
                    "Epochs", min_value=1, max_value=500, value=d_epochs, step=1
                )
            with col2:
                lr = st.number_input(
                    "Learning rate", min_value=1e-5, max_value=1e-2, value=LR_AE,
                    step=1e-5, format="%.5f"
                )
            with col3:
                batch_size = st.number_input(
                    "Batch size", min_value=2, max_value=128, value=d_batch, step=1
                )
            with col4:
                cache_size = st.number_input(
                    "RAM cache size", min_value=2, max_value=20000, value=d_cache, step=10
                )

            col1, col2, col3 = st.columns(3)
            with col1:
                max_batches = st.number_input(
                    "Max batches / epoch (0 = all)", min_value=0, max_value=10000, value=d_max, step=1,
                    help="On CPU, keep this small (e.g. 1-3) so the run finishes quickly.",
                )
            with col2:
                seed = st.number_input("Seed", min_value=0, max_value=999999, value=DEFAULT_SEED, step=1)
            with col3:
                refresh_cache = st.checkbox(
                    "Refresh cache every epoch", value=not quick,
                    help="Fetches new images from the dataset after each epoch. Turn off for Quick test.",
                )

            st.caption(
                f"Fixed image size: {IMAGE_SIZE}×{IMAGE_SIZE}. Autoencoder Baseline uses L1 loss only "
                "(faster and lighter than Pix2Pix)."
            )
            submitted = st.form_submit_button("🚀 Start Autoencoder Training", type="primary")
            if submitted:
                cfg = {
                    "dataset": HF_DATASET,
                    "image_size": IMAGE_SIZE,
                    "batch_size": int(batch_size),
                    "cache_size": int(cache_size),
                    "seed": int(seed),
                    "source": dataset_source,
                    "epochs": int(epochs),
                    "lr": float(lr),
                    "max_batches": int(max_batches),
                    "refresh_cache": bool(refresh_cache),
                }
                _run_training("autoencoder", cfg)


# ------------------------------- Evaluate ----------------------------------
with tab_eval:
    st.subheader("📊 Evaluate & Compare")
    st.caption(
        "Evaluate L1 and PSNR on images from a stream separate from the training images (with a different seed) — "
        "choose Quick for local testing or Notebook settings."
    )

    eval_mode = st.radio(
        "Model",
        ["Pix2Pix (UNet)", "Autoencoder Baseline", "Compare Both"],
        horizontal=True,
        key="eval_mode",
        help="'Pix2Pix (UNet)' also lists HintUNet and HintDDColor checkpoints; they are detected automatically.",
    )

    eval_paths: dict[str, Path] = {}
    selector_cols = st.columns(2)
    with selector_cols[0]:
        if eval_mode in ("Pix2Pix (UNet)", "Compare Both"):
            p = _choose_checkpoint("pix2pix", "Pix2Pix checkpoint", "eval_ckpt_pix2pix")
            if p:
                eval_paths["pix2pix"] = p
    with selector_cols[1]:
        if eval_mode in ("Autoencoder Baseline", "Compare Both"):
            p = _choose_checkpoint("autoencoder", "Autoencoder checkpoint", "eval_ckpt_autoencoder")
            if p:
                eval_paths["autoencoder"] = p

    eval_ready = bool(eval_paths) and all(eval_paths.values())
    if not eval_ready:
        _show_checkpoint_selector_missing()

    eval_preset = st.radio(
        "Evaluation preset",
        ["Quick (16 images — fast)", "Notebook (200 images / 20 batches)"],
        horizontal=True,
        key="eval_preset",
        help="Quick is suitable for a local CPU machine and uses the rows API. Notebook settings are larger and slower.",
    )
    eval_quick = eval_preset.startswith("Quick")
    eval_source_label = st.radio(
        "Evaluation data source",
        DATA_SOURCE_OPTIONS,
        index=0 if eval_quick else 1,
        horizontal=True,
        key=f"eval_source_{'quick' if eval_quick else 'full'}",
        help=SOURCE_HELP,
    )
    eval_source = _source_key(eval_source_label)
    d_cache, d_batch, d_max = (
        (16, 8, 2) if eval_quick else (DEFAULT_EVAL_CACHE_SIZE, DEFAULT_BATCH_SIZE, DEFAULT_EVAL_BATCHES)
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        eval_cache_size = st.number_input(
            "Eval cache size", min_value=2, max_value=5000, value=d_cache, step=2
        )
    with col2:
        eval_batch_size = st.number_input(
            "Batch size", min_value=2, max_value=128, value=d_batch, step=1
        )
    with col3:
        eval_max_batches = st.number_input(
            "Max eval batches", min_value=1, max_value=1000, value=d_max, step=1
        )

    eval_tta = st.checkbox(
        "Flip TTA for HintDDColor (slower, slightly better)",
        value=False,
        key="eval_tta",
        help="Applies only to HintDDColor checkpoints; other architectures ignore it.",
    )

    run_eval = st.button(
        "📊 Start Evaluation",
        type="primary",
        key="eval_run",
        disabled=not eval_ready,
    )

    if run_eval and eval_ready:
        ts = time.strftime("%Y%m%d_%H%M%S")
        st.info(
            f"Dataset: `{HF_DATASET}` · Source: **{eval_source_label}** · "
            f"Eval images: {eval_cache_size} · Device: {device_label(device)}"
        )
        eval_progress = st.progress(0.0, text="Preparing evaluation images...")

        def on_eval_cache(filled, target, skipped):
            eval_progress.progress(
                min(1.0, filled / max(target, 1)),
                text=f"Preparing evaluation images: {filled}/{target}",
            )

        try:
            eval_dataset = build_dataset(
                dataset_name=HF_DATASET,
                image_size=IMAGE_SIZE,
                cache_size=int(eval_cache_size),
                seed=DEFAULT_EVAL_SEED,
                progress_callback=on_eval_cache,
                source=eval_source,
            )
        except Exception as exc:
            eval_progress.empty()
            st.error(f"Failed to prepare the dataset: {type(exc).__name__}: {exc}")
        else:
            eval_progress.progress(1.0, text=f"✅ Evaluation images ready: {len(eval_dataset)}")
            eval_loader = make_loader(
                eval_dataset,
                batch_size=int(eval_batch_size),
                shuffle=False,
                device=device,
                drop_last=False,
            )
            if len(eval_loader) == 0:
                st.error("No batches for evaluation — increase Eval cache size.")
            else:
                first_bw, first_color = next(iter(eval_loader))
                first_bw = first_bw[:3].detach().cpu()
                first_color = first_color[:3].detach().cpu()

                results: list[dict] = []
                grids: dict[str, Image.Image] = {}
                labels = {
                    kind: _display_model_label(kind, path) for kind, path in eval_paths.items()
                }
                batch_progress = st.progress(0.0, text="Batch 0/0")
                for kind in eval_paths:
                    model = load_model_for_inference(kind, eval_paths[kind], device)
                    st.write(f"**{labels[kind]}** — `{_rel(eval_paths[kind])}`")

                    def on_eval_batch(batch_idx, total, info):
                        batch_progress.progress(
                            min(1.0, batch_idx / max(total, 1)),
                            text=(
                                f"{labels[kind]} — batch {batch_idx}/{total} · "
                                f"L1: {info['l1']:.4f} · PSNR: {info['psnr']:.2f} dB"
                            ),
                        )

                    metrics = evaluate(
                        model,
                        eval_loader,
                        device,
                        max_batches=int(eval_max_batches),
                        on_batch=on_eval_batch,
                        tta=eval_tta,
                    )
                    results.append(
                        {
                            "Model": labels[kind],
                            "Checkpoint": _rel(eval_paths[kind]),
                            "L1 loss": round(metrics["l1"], 4),
                            "PSNR (dB)": round(metrics["psnr"], 2),
                            "Batches": metrics["batches"],
                        }
                    )
                    grid = make_sample_grid(
                        model,
                        first_bw,
                        first_color,
                        device,
                        max_items=min(3, int(first_bw.shape[0])),
                    )
                    grid_path = save_pil(grid, APP_EVAL_DIR / f"eval_{kind}_{ts}.png")
                    grids[kind] = grid
                    st.caption(f"Sample grid saved: `{_rel(grid_path)}`")

                st.markdown("#### Results")
                st.dataframe(results, width="stretch", hide_index=True)

                st.markdown("#### Evaluation Samples (B&W / Prediction / Ground Truth)")
                grid_cols = st.columns(len(grids))
                for col, (kind, grid) in zip(grid_cols, grids.items()):
                    with col:
                        st.image(
                            grid,
                            caption=labels[kind],
                            width="stretch",
                        )

                report_path = _write_json(
                    APP_EVAL_DIR / f"eval_{ts}.json",
                    {
                        "date": ts,
                        "dataset": HF_DATASET,
                        "source": eval_source,
                        "preset": eval_preset,
                        "cache_size": int(eval_cache_size),
                        "batch_size": int(eval_batch_size),
                        "max_batches": int(eval_max_batches),
                        "results": results,
                    },
                )
                st.success(f"Report saved: `{_rel(report_path)}`")


# ------------------------------- Results -----------------------------------
with tab_results:
    st.subheader("📁 Checkpoints")
    entries = list_checkpoints()
    if entries:
        table = [
            {
                "Model": _display_model_label(item["kind"], item["path"]),
                "Checkpoint": item["rel_path"],
                "Size (MB)": round(item["size_mb"], 1),
                "Modified": item["modified_str"],
            }
            for item in entries
        ]
        st.dataframe(table, width="stretch", hide_index=True)
    else:
        st.info(
            "No checkpoints yet. Train a model from the 🚀 Train tab, or place an existing checkpoint "
            "in `checkpoints/` (Pix2Pix) or `checkpoints_autoencoder/` (Autoencoder)."
        )

    st.caption(
        "If you have a checkpoint from Kaggle (for example `checkpoints/manga_colorizer_pix2pix_final.pth` or the "
        "strongest model `checkpoints/manga_colorizer_hintddcolor_best.pt`, ~870 MB), download it and place it at the "
        "same path here; it will appear in the selection lists. Hint-guided checkpoints — `HintDDColor` "
        "(`manga_colorizer_hintddcolor_best.pt`) and `HintUNet` (`manga_colorizer_hint_final.pth`, 7 input channels) — "
        "are detected automatically and unlock the optional color-hint canvas in the Colorize tab."
    )

    st.divider()
    st.subheader("🖼️ Latest Saved Results")
    image_exts = {".png", ".jpg", ".jpeg", ".webp"}
    gallery_dirs = [
        APP_INFERENCE_DIR,
        APP_EVAL_DIR,
        APP_TRAIN_DIR,
        OUTPUT_DIR / "visualizations",
        OUTPUT_DIR / "demo",
        OUTPUT_DIR / "loss_plots",
        AUTOENCODER_OUTPUT_DIR / "visualizations",
        AUTOENCODER_OUTPUT_DIR / "demo",
    ]
    images: list[dict] = []
    seen_imgs: set[Path] = set()
    for folder in gallery_dirs:
        if not folder.exists():
            continue
        for file in folder.rglob("*"):
            if not file.is_file() or file.suffix.lower() not in image_exts:
                continue
            resolved = file.resolve()
            if resolved in seen_imgs:
                continue
            seen_imgs.add(resolved)
            stat = file.stat()
            images.append(
                {
                    "path": file,
                    "modified": stat.st_mtime,
                    "modified_str": time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime)),
                }
            )
    images.sort(key=lambda item: item["modified"], reverse=True)
    images = images[:18]

    if not images:
        st.info("No saved result images yet. Once you colorize an image or run training/evaluation, they will appear here.")
    else:
        cols_per_row = 3
        for start in range(0, len(images), cols_per_row):
            row = images[start : start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, item in zip(cols, row):
                with col:
                    st.image(
                        str(item["path"]),
                        caption=f"{_rel(item['path'])} · {item['modified_str']}",
                        width="stretch",
                    )
