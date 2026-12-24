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

> **Baseline included:** [`autoencoder_baseline.ipynb`](autoencoder_baseline.ipynb) trains a simpler
> Encoder–Decoder autoencoder with L1 loss only, for comparison against the full Pix2Pix pipeline.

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
├── manga_colorization.ipynb   # Full Pix2Pix training + evaluation + inference notebook
├── autoencoder_baseline.ipynb # L1-only Encoder–Decoder autoencoder baseline
├── requirements.txt           # Python dependencies
├── .gitignore                 # Ignores checkpoints, outputs, caches and secrets
└── README.md
```

---

## Notes & Next Steps

- The notebook is committed **without outputs** to keep the repository lightweight; run it to
  generate checkpoints, loss curves and sample colorizations.
- **Resuming:** set the checkpoint path and call `load_generator()` (supports both the Stage 1
  `model_state_dict` format and the Stage 2 `generator` format).
- **Hugging Face upload:** the optional upload cell targets `ahmedmousa44/manga-colorizer` and only
  runs when `HF_TOKEN` is available (environment variable or a Kaggle notebook secret); otherwise it
  skips safely. **Never hardcode tokens in a notebook.**
- **Improving color quality:** train longer, tune the L1/adversarial weights, try attention or
  UNet++ generators, replace BatchNorm with InstanceNorm, or use patch-based full-resolution training.
- **Beyond PSNR/L1:** add FID, a color-consistency metric, or a human preference study for a fuller
  evaluation of colorization quality.
