# 🎨 Manga Colorization with Pix2Pix

Automatic colorization of black-and-white manga panels with a **conditional GAN (Pix2Pix)**:
a **UNet generator** with skip connections and a **PatchGAN discriminator**, trained on the
[`MichaelP84/manga-colorization-dataset`](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset)
(11,920 One Piece manga panels).

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](manga_colorization.ipynb)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset)

---

## Overview

The notebook in this repository is an end-to-end pipeline that turns a 256×256 grayscale manga
panel into a colorized RGB panel:

- **Streaming dataset + RAM cache** — panels are streamed from Hugging Face and resized on the fly,
  so the full ~21 GB dataset is never downloaded to disk.
- **Two-stage training**
  1. **Generator pretraining** with L1 pixel loss + VGG19 perceptual loss.
  2. **Pix2Pix adversarial fine-tuning** with a PatchGAN discriminator (LSGAN + weighted L1).
- **Checkpointing, evaluation and inference** — periodic checkpoints, L1/PSNR evaluation on a fresh
  stream, single-image and interactive upload demos, and an optional Hugging Face Hub upload helper
  (default target: `ahmedmousa44/manga-colorizer`).
- **GPU-ready** — designed for a Kaggle T4 (or Colab GPU) runtime.
- **Local Studio app** — a Streamlit UI ([`app.py`](app.py)) to colorize images, train both models,
  evaluate/compare them and browse checkpoints/results without opening a notebook.

> **Baseline included:** [`autoencoder_baseline.ipynb`](autoencoder_baseline.ipynb) trains a simpler
> Encoder–Decoder autoencoder with L1 loss only, for comparison against the full Pix2Pix pipeline.
>
> **Trials included:** [`trials.ipynb`](trials.ipynb) turns the 11 historical versions (`v1`–`v11`) into
> runnable, controlled experiments executed on a Kaggle Tesla T4.

---

## Architecture

```text
                 ┌──────────────────────────────────────────────┐
 B&W panel  ───► │  UNet Generator                              │ ───► Colorized panel
 (3×256×256)     │  enc: 64 → 128 → 256 → 512 → bottleneck 1024 │      (3×256×256, Tanh)
                 │  dec: 512 → 256 → 128 → 64 (skip connections) │
                 └──────────────────────────────────────────────┘
                                    │
           Stage 1: L1 + 0.05 × VGG19 perceptual loss
           Stage 2: 120 × L1 + LSGAN adversarial loss
                                    │
                 ┌──────────────────────────────────────────────┐
                 │  PatchGAN Discriminator (input: B&W + color) │ ───► 30×30 patch scores
                 └──────────────────────────────────────────────┘
```

| Component | Details |
|---|---|
| **Generator** | UNet, 4 downsampling blocks (`64 → 128 → 256 → 512`), bottleneck `1024`, skip connections, `Tanh` output (~31M parameters) |
| **Discriminator** | PatchGAN conditioned on the B&W input (6 input channels), 30×30 patch output (~2.8M parameters) |
| **Losses** | L1 pixel loss, LSGAN adversarial loss, VGG19 perceptual loss (Stage 1) |
| **Optimizers** | Adam, `lr_G = 2e-4`, `lr_D = 1e-4`, `betas = (0.5, 0.999)` |
| **Input / Output** | 256×256 RGB (grayscale replicated to 3 channels) → 256×256 RGB in `[-1, 1]` |

---

## Autoencoder Baseline

[`autoencoder_baseline.ipynb`](autoencoder_baseline.ipynb) is a lightweight comparison notebook
using the same dataset and streaming loader with a plain Encoder–Decoder autoencoder:

| | Autoencoder baseline | Pix2Pix (`manga_colorization.ipynb`) |
|---|---|---|
| **Model** | Encoder–Decoder, no skip connections (~5.5M parameters) | UNet generator (~31M) + PatchGAN discriminator (~2.8M) |
| **Loss** | L1 pixel loss only | L1 + VGG19 perceptual (Stage 1), then L1 + LSGAN (Stage 2) |
| **Training** | 10 epochs, single stage | 5 pretraining + 10 adversarial epochs |
| **Use case** | Fast, stable baseline | Higher-quality colorization with sharper, more vivid results |

---

## 11-Version Trials (`trials.ipynb`)

[`trials.ipynb`](trials.ipynb) turns the 11 historical notebook versions (`v1`–`v11`) into runnable
code for one controlled benchmark. It was executed on a Kaggle Tesla T4
([`ahmedmousa44/manga-colorization-trials`](https://www.kaggle.com/code/ahmedmousa44/manga-colorization-trials))
with a shared budget: **2 epochs over 1,024 training pairs (128 steps)**, seed `42`, and evaluation
on the same **64 validation pairs** in `[0, 1]` (L1 lower is better, PSNR in dB higher is better).

| Version | Phase | Recipe | Val L1 | Val PSNR (dB) | Time (s) |
|---|---|---|---:|---:|---:|
| v1 | Autoencoder | `autoencoder-l1`, `lr=1e-3` | 0.1125 | 14.70 | 22.1 |
| v2 | UNet | `unet-l1-lr5e-3` | 0.0534 | 21.30 | 122.4 |
| v3 | UNet | `unet-l1-lr5e-3` (structure fix) | 0.0538 | 21.10 | 124.8 |
| v4 | UNet | `unet-l1-lr5e-3` (data helpers) | 0.0566 | 20.64 | 125.2 |
| v5 | UNet | `unet-l1-lr5e-3` (quick-test workflow) | 0.0470 | 21.71 | 124.2 |
| v6 | UNet + VGG | `unet-vgg-lr2e-4` | **0.0454** | 21.71 | 163.9 |
| v7 | UNet + VGG | `unet-vgg-lr2e-4` (checkpointing) | 0.0455 | **21.77** | 161.3 |
| v8 | PatchGAN / GAN | `unet-gan-lp100` | 0.0501 | 21.42 | 219.4 |
| v9 | PatchGAN / GAN | `unet-gan-lp100` (loss plots) | 0.0523 | 20.85 | 220.5 |
| v10 | PatchGAN / GAN | `unet-gan-lp120` | 0.0521 | 21.12 | 219.5 |
| v11 | PatchGAN / GAN | `unet-gan-lp120` (markdown demos) | 0.0499 | 21.36 | 219.0 |

- **Best validation L1:** v6 (UNet + VGG19 perceptual loss), `0.0454`.
- **Best validation PSNR:** v7 (UNet + VGG19 perceptual loss), `21.77 dB`.
- **Fastest:** v1 (Autoencoder), `22.1s`.
- **Duplicates by design:** v3–v5 share v2's recipe, v7 shares v6's, v9 shares v8's, and v11 shares
  v10's; they differ only in notebook structure, logging/plots or helpers, so small differences are
  normal T4 run-to-run variance.
- **Clean reimplementation:** the hardcoded token and duplicate `train_gan_epoch` definition from the
  historical snapshots were intentionally not reproduced.

---

## Dataset

- **Source:** [`MichaelP84/manga-colorization-dataset`](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset)
- **Content:** 11,920 One Piece manga panels with paired B&W (`bw_image`) and color (`color_image`) images
- **Loading:** `datasets.load_dataset(..., split="train", streaming=True)`

> The dataset contains One Piece manga panels (© Eiichiro Oda / Shueisha) and is intended for
> research and educational use. Review the dataset card and respect the original copyrights.

---

## Getting Started

### Kaggle (recommended)

1. Create a new Kaggle notebook and enable a GPU (`T4`).
2. Upload `manga_colorization.ipynb` and run all cells.
3. Checkpoints and visualizations are written under `checkpoints/` and `outputs/` in the working directory.

### Google Colab

1. Upload `manga_colorization.ipynb`.
2. `Runtime → Change runtime type → GPU`.
3. Run all cells.

### Locally

```bash
pip install -r requirements.txt
jupyter lab manga_colorization.ipynb
```

A CUDA-capable GPU is strongly recommended; training on CPU is possible but very slow.

---

## Local Studio App (Streamlit)

[`app.py`](app.py) is a local web app built on the reusable [`manga_app/`](manga_app) package.
It uses the same architectures, losses, hyperparameters, checkpoint formats and output folders
as the notebooks, and works with the Kaggle checkpoint directly.

```bash
pip install -r requirements-app.txt
python -m streamlit run app.py
```

On Windows you can also double-click [`run_app.bat`](run_app.bat), which checks dependencies and
opens the app at <http://localhost:8501>.

| Tab | What it does |
|---|---|
| 🎨 **Colorize** | Upload a B&W (or any) image, pick a checkpoint, colorize it, compare Pix2Pix vs Autoencoder, and download the colored PNG |
| 🚀 **Train** | Train Pix2Pix (Stage 1 + Stage 2) or the Autoencoder baseline, with live loss charts, progress bars, sample grids and checkpoints |
| 📊 **Evaluate & Compare** | Compute L1 loss and PSNR on a separate stream of panels, compare both models, view sample grids and save a JSON report |
| 📁 **Results & Checkpoints** | List discovered checkpoints and browse saved result grids, loss plots and inference outputs |

**Using the Kaggle checkpoint.** Checkpoints are discovered automatically from
`checkpoints/` (Pix2Pix / pretraining) and `checkpoints_autoencoder/` (Autoencoder). Put the file
downloaded from the Kaggle run at `checkpoints/manga_colorizer_pix2pix_final.pth` (a manual path
can also be typed in the checkpoint selector). Checkpoints and outputs are git-ignored and are not
committed to the repository.

**Quick test vs Full training.** The app defaults to a **Quick test** preset so everything can be
verified on a CPU in seconds:

| | Quick test | Full (notebook settings) |
|---|---|---|
| **Pix2Pix** | 1 pretrain + 1 GAN epoch, batch 2, cache 8, 1 batch/epoch, VGG disabled | 5 pretrain + 10 GAN epochs, batch 16, cache 1000, all batches, `VGG_WEIGHT=0.05` |
| **Autoencoder** | 2 epochs, batch 4, cache 16, 2 batches/epoch | 10 epochs, batch 16, cache 1000, all batches |
| **Evaluation** | 16 images, batch 8, 2 batches | 200 images, batch 16, up to 20 batches |
| **Data source** | Hugging Face **rows API** (small JSON pages + images, ready in seconds) | Classic `datasets` **streaming** (same as notebooks; waits for a ~500 MB parquet shard) |

- Quick test is a pipeline smoke test, **not** a quality run — use Full training on a GPU for real
  results. The source selector lets you mix presets (for example, Full settings with the rows API).
- Full Pix2Pix training downloads the pretrained VGG19 weights on first use (handled by `torchvision`).
- Before a new run overwrites `manga_colorizer_pix2pix_final.pth` or `autoencoder_final.pth`, the app
  copies the existing file to `checkpoints/_backups/` or `checkpoints_autoencoder/_backups/`
  (backups are hidden from the checkpoint lists but can be loaded via the manual path field).
- App outputs go to `outputs/app/inference/`, `outputs/app/eval/` and `outputs/app/train/`; the
  gallery also shows `outputs/visualizations/`, `outputs/loss_plots/` and the Autoencoder output folders.
- The app works without a GPU. Inference takes under a second per 256×256 image on CPU; full
  training is intended for a CUDA GPU (Kaggle T4 / Colab) or Apple MPS.

---

## Notebook Walkthrough

| Section | What it does |
|---|---|
| 1. Setup | Installs `datasets` / `huggingface_hub`, imports libraries, selects GPU |
| 2. Configuration | Dataset, image size, batch size, epochs, learning rates and loss weights in one place |
| 3. Dataset | `MangaColorizationDataset` (streaming + RAM cache), preview of examples, `DataLoader` |
| 4. Model architecture | `UNet` generator and `PatchGANDiscriminator` |
| 5. Losses & optimizers | `VGGPerceptualLoss`, L1, LSGAN, Adam optimizers |
| 6. Training | Stage 1 pretraining, Stage 2 Pix2Pix fine-tuning, checkpointing, loss plots and visualizations |
| 7. Evaluation | L1 loss and PSNR on a fresh stream of panels |
| 8. Inference demo | Load a checkpoint and colorize an image path or an uploaded file |
| 9. Export | Optional upload of the final checkpoint to the Hugging Face Hub |

### Key configuration

| Parameter | Default | Description |
|---|---|---|
| `IMAGE_SIZE` | `256` | Square resize applied to inputs and targets |
| `BATCH_SIZE` | `16` | Training batch size |
| `CACHE_SIZE` | `1000` | Number of image pairs kept in RAM per cache refresh |
| `PRETRAIN_EPOCHS` | `5` | Stage 1 epochs (L1 + perceptual loss) |
| `GAN_EPOCHS` | `10` | Stage 2 epochs (Pix2Pix adversarial training) |
| `LR_G` / `LR_D` | `2e-4` / `1e-4` | Generator / discriminator learning rates |
| `LAMBDA_PIXEL` / `LAMBDA_GAN` | `120` / `1` | Loss weights for Stage 2 |
| `VGG_WEIGHT` | `0.05` | Perceptual loss weight for Stage 1 |

Increase the epoch counts and `CACHE_SIZE` for longer runs if GPU time allows.

---

## Repository Structure

```text
.
├── app.py                      # Local Streamlit Studio app (colorize / train / evaluate / results)
├── manga_app/                  # Reusable app package
│   ├── config.py               # Paths, defaults, device selection
│   ├── models.py               # UNet, PatchGAN, Autoencoder
│   ├── data.py                 # Streaming dataset, rows API source, RAM cache, DataLoader
│   ├── training.py             # Losses, train/eval loops, checkpoint save/load/backup
│   ├── imaging.py              # PIL/tensor helpers, inference, sample grids, loss plots
│   └── inference.py            # Checkpoint loading for colorization
├── run_app.bat                 # Windows launcher for the Streamlit app
├── requirements.txt            # Core notebook/app dependencies
├── requirements-app.txt        # Core requirements + Streamlit
├── manga_colorization.ipynb    # Full Pix2Pix training + evaluation + inference notebook
├── autoencoder_baseline.ipynb  # L1-only Encoder–Decoder autoencoder baseline
├── trials.ipynb                # Runnable 11-version benchmark (v1–v11) executed on Kaggle T4
├── .gitignore                  # Ignores checkpoints, outputs, caches and secrets
└── README.md
```

---

## Notes & Next Steps

- All three notebooks (`manga_colorization.ipynb`, `autoencoder_baseline.ipynb`, `trials.ipynb`)
  are committed **with their actual executed outputs** so they read directly on GitHub without
  running them first. The two training notebooks contain the full Kaggle GPU runs (training logs,
  loss curves, sample grids and evaluation results); `trials.ipynb` contains the executed 11-trial
  benchmark (trial logs, results tables, metric charts and prediction grids). Checkpoints and
  generated output folders stay out of Git. To stay below GitHub's 10 MB notebook rendering limit,
  their embedded PNG figures are stored as high-quality JPEG at the original resolution; code, logs,
  metrics and execution counts are unchanged (`trials.ipynb` is ~1.4 MB after compression).
- **Resuming:** set the checkpoint path and call `load_generator()` (supports both the Stage 1
  `model_state_dict` format and the Stage 2 `generator` format).
- **Hugging Face upload:** the optional upload cell targets `ahmedmousa44/manga-colorizer` and only
  runs when `HF_TOKEN` is available (environment variable or a Kaggle notebook secret); otherwise it
  skips safely. **Never hardcode tokens in a notebook.**
- **Improving color quality:** train longer, tune the L1/adversarial weights, try attention or
  UNet++ generators, replace BatchNorm with InstanceNorm, or use patch-based full-resolution training.
- **Beyond PSNR/L1:** add FID, a color-consistency metric, or a human preference study for a fuller
  evaluation of colorization quality.
