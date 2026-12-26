# 🎨 Manga Colorization with Pix2Pix

Automatic colorization of black-and-white manga panels with a **conditional GAN (Pix2Pix)**:
a **UNet generator** with skip connections and a **PatchGAN discriminator**, trained on the
[`MichaelP84/manga-colorization-dataset`](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset)
(11,920 One Piece manga panels).

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](manga_colorization.ipynb)
[![Hint-Guided](https://img.shields.io/badge/Notebook-Hint--Guided%20Colorization-ff7a00?logo=jupyter&logoColor=white)](hint_colorization.ipynb)
[![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset)

---

## Overview

`manga_colorization.ipynb` is an end-to-end pipeline that turns a 256×256 grayscale manga
panel into a colorized RGB panel:

- **Full-dataset RAM cache** — all 11,920 pairs are streamed once, resized to 256×256 and kept in RAM
  as compact `uint8` tensors (~4.7 GB), so the full ~21 GB dataset is never downloaded to disk.
  A fixed random **1,000-pair validation split** is held out and never trained on.
- **Two-stage training** (30 pretraining epochs + 8 Pix2Pix epochs over the full training split)
  1. **Generator pretraining** with L1 pixel loss + ImageNet-normalized VGG19 perceptual loss.
  2. **Pix2Pix adversarial fine-tuning** with a PatchGAN discriminator (LSGAN + weighted L1).
- **Stable, efficient training** — mixed precision (AMP) on CUDA, cosine learning-rate decay,
  gradient clipping and an exponential moving average (EMA) of the generator weights.
- **Checkpointing, evaluation and inference** — best-validation checkpoints
  (`pretrained_generator.pth`, `pix2pix_best.pth`, `manga_colorizer_pix2pix_final.pth`),
  held-out L1/PSNR evaluation, single-image and interactive upload demos, and an optional
  Hugging Face Hub upload helper (default target: `ahmedmousa44/manga-colorizer`).
- **Sharp line art at inference** — the demo and the app keep the input's CIELAB luminance
  channel and take only the model's predicted color (`a*`/`b*`) channels.
- **Hint-guided colorization (fix for wrong hues)** — [`hint_colorization.ipynb`](hint_colorization.ipynb)
  fine-tunes the Stage 1 generator into a 7-channel `HintUNet` that accepts optional user color hints
  (a few painted dabs), so ambiguous colors such as hair or backgrounds can be steered directly.
  The Streamlit app detects hint checkpoints automatically and shows a brush canvas.
- **GPU-ready** — designed for a Kaggle T4 (or Colab GPU) runtime.
- **Local Studio app** — a Streamlit UI ([`app.py`](app.py)) to colorize images, train both models,
  evaluate/compare them and browse checkpoints/results without opening a notebook.

> **Latest results:** see [Latest Full-Data Pix2Pix Run](#latest-full-data-pix2pix-run) for the
> executed Kaggle T4 run (held-out validation metrics, sample grids and training curves), and
> [Hint-Guided Colorization](#hint-guided-colorization-fixing-wrong-hues) for the hint-following
> fine-tune that fixes ambiguous hues (`hint_colorization.ipynb`, executed on Kaggle T4).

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
           Stage 1: L1 + 0.03 × VGG19 perceptual loss (30 epochs)
           Stage 2: 120 × L1 + LSGAN adversarial loss (8 epochs)
                                    │
                 ┌──────────────────────────────────────────────┐
                 │  PatchGAN Discriminator (input: B&W + color) │ ───► 30×30 patch scores
                 └──────────────────────────────────────────────┘
```

| Component | Details |
|---|---|
| **Generator** | UNet, 4 downsampling blocks (`64 → 128 → 256 → 512`), bottleneck `1024`, skip connections, `Tanh` output (~31M parameters) |
| **Discriminator** | PatchGAN conditioned on the B&W input (6 input channels), 30×30 patch output (~2.8M parameters) |
| **Losses** | L1 pixel loss, LSGAN adversarial loss, ImageNet-normalized VGG19 perceptual loss (Stage 1) |
| **Optimizers** | Adam, `lr_G = 2e-4`, `lr_D = 1e-4`, `betas = (0.5, 0.999)`, cosine LR decay |
| **Training recipe** | Full training split (10,920 pairs), 30 pretrain + 8 GAN epochs, batch 16, AMP, gradient clipping 5.0, EMA decay 0.999 |
| **Validation** | 1,000 random held-out pairs (seed 42), never trained on; best validation PSNR selects checkpoints |
| **Input / Output** | 256×256 RGB (grayscale replicated to 3 channels) → 256×256 RGB in `[-1, 1]` |
| **Inference** | Raw RGB output for metrics; LAB luminance-preserved output in demos/app for crisp line art |

---

## Latest Full-Data Pix2Pix Run

[`manga_colorization.ipynb`](manga_colorization.ipynb) was executed end-to-end on a Kaggle Tesla T4
([`ahmedmousa44/manga-colorization-with-pix2pix`](https://www.kaggle.com/code/ahmedmousa44/manga-colorization-with-pix2pix),
version 2, PyTorch `2.11.0+cu130`, 15.6 GB GPU). Notebook execution took **4h 56m**: streaming and
caching all 11,920 pairs took 18.2 min, Stage 1 pretraining took 222.4 min (30 epochs), and Stage 2
Pix2Pix fine-tuning took 55.0 min (8 epochs). The 10,920 training / 1,000 held-out validation split
(seed `42`) has zero overlap; metrics below are computed on the full 1,000 unseen validation pairs
from raw model outputs in `[0, 1]` (L1 in `[-1, 1]` is also listed for comparison with older logs).

| Checkpoint | Selected epoch | Val L1 `[0, 1]` | Val L1 `[-1, 1]` | Val PSNR (dB) |
|---|---:|---:|---:|---:|
| `pretrained_generator.pth` (Stage 1 best EMA) | 30 | **0.0304** | **0.0609** | **23.15** |
| `manga_colorizer_pix2pix_final.pth` (Stage 2 best EMA) | 6 | 0.0309 | 0.0618 | 22.89 |

The previous shorter run (5 pretraining + 10 GAN epochs over 1,000-image cache windows, not a true
held-out split) reported L1 `[-1, 1]` `0.1008` and PSNR `20.20 dB`; converting L1 to `[0, 1]`
(`0.0504`), the new final model reduces held-out L1 by about **39%** and improves PSNR by
**+2.69 dB**. Training curves show Stage 1 validation PSNR rising from 21.24 dB (epoch 1) to
23.15 dB (epoch 30); in Stage 2 the generator GAN loss falls from 0.43 after epoch 2 to 0.34 at
epoch 8 while discriminator loss stabilizes around 0.22–0.23.

**What visibly improved:** colors are far more vivid and varied than the old washed-out/sepia
outputs — hair, skin, clothing and backgrounds get distinct colors — and line art stays sharp.
The validation grid and demo show both the raw model output and the luminance-preserved output;
the two are nearly identical because the model's own lightness is already clean, so the LAB
post-process is a safe sharpening option rather than a fix for wrong colors.

**What still needs improvement:** semantic color accuracy is not reliable yet. In some panels the
model picks a plausible but wrong hue — for example an orange-haired character comes out with blue
hair, and some warm pink/green/yellow backgrounds shift to blue, purple or teal. GAN fine-tuning
raised color saturation without beating Stage 1 on pixel metrics (22.89 vs 23.15 dB; best GAN
validation epoch was 6 of 8).
Reasonable next adjustments include using the Stage 1 checkpoint when fidelity matters most,
strengthening/adjusting Stage 2 (lower `LAMBDA_PIXEL`, more GAN epochs, feature-matching or
perceptual loss during GAN, or stronger/deeper VGG perceptual loss), adding a chroma/LAB loss or
longer Stage 1 training, and for true semantic correctness moving beyond a patch UNet to
attention/UNet++/InstanceNorm variants, reference-based or hint-guided colorization, or a
diffusion-based colorizer. The delivered notebook, checkpoint and app all reflect the completed
run above.

**Follow-up implemented:** the hint-guided fine-tune below adds direct user control over ambiguous
hues while keeping (and slightly improving) automatic no-hint quality — see
[Hint-Guided Colorization](#hint-guided-colorization-fixing-wrong-hues).

---

## Hint-Guided Colorization (Fixing Wrong Hues)

Automatic colorization is inherently ambiguous on grayscale manga: the same shading can correspond
to many plausible hues, so the model sometimes picks a wrong one (for example orange hair rendered
blue, or warm backgrounds shifted to blue/purple/teal). [`hint_colorization.ipynb`](hint_colorization.ipynb)
fixes this by fine-tuning the Stage 1 generator into a **hint-conditioned UNet** that accepts
optional color hints painted by the user, while still supporting fully automatic mode.

| | |
|---|---|
| **Base checkpoint** | Stage 1 best EMA generator (`pretrained_generator.pth`, epoch 30) — the strongest automatic checkpoint from the run above |
| **Generator** | `HintUNet`: the same UNet with **7 input channels** — grayscale RGB (3) + hint RGB (3) + hint mask (1) |
| **Initialization** | 3-channel weights copied from Stage 1; the 4 new hint channels start at **zero**, so at initialization `HintUNet(no hints)` is numerically identical to Stage 1 (`max diff = 0.00e+00`) |
| **Hint simulation** | 1–8 random filled ellipses per training image, colored with the ground-truth pixels under them; **15% of images get no hints** to preserve automatic mode |
| **Fine-tuning** | 10 epochs (10,920 train / 1,000 held-out pairs, seed 42), L1 + `0.03` × ImageNet-normalized VGG19 loss, Adam `lr 2e-4 → 1e-5` cosine, `betas (0.5, 0.999)`, batch 16, AMP, gradient clipping 5.0, EMA 0.999 |
| **Selection** | Best EMA checkpoint by held-out PSNR with **5 oracle hints** (ephemeral `hint_best.pth`); no-hint PSNR/L1 tracked every epoch |
| **Executed run** | [`ahmedmousa44/manga-colorization-with-color-hints`](https://www.kaggle.com/code/ahmedmousa44/manga-colorization-with-color-hints) — Kaggle Tesla T4 (15.6 GB), PyTorch `2.11.0+cu130`; ~20 min dataset cache + **71.2 min** fine-tuning; best epoch **9** |
| **Shipped checkpoint** | `checkpoints/manga_colorizer_hint_final.pth` (git-ignored, ~118.5 MB) |

### Held-out results

Metrics on the full **1,000 unseen validation pairs** from raw model outputs in `[0, 1]`
(same split and evaluation code as the main run). Hints are **oracle hints**: random ellipses
colored with the ground-truth pixels underneath them, which simulates user-painted dabs.

| Model / hint budget | Hint coverage | Val L1 `[0, 1]` | Val PSNR (dB) |
|---|---:|---:|---:|
| Stage 1 baseline (no hints) | – | 0.0304 | 23.15 |
| `HintUNet` (no hints — automatic mode) | – | **0.0298** | **23.34** |
| `HintUNet` + 1 oracle hint | 1.6% | 0.0289 | 23.54 |
| `HintUNet` + 3 oracle hints | 4.7% | 0.0275 | 23.91 |
| `HintUNet` + 6 oracle hints | 9.3% | **0.0254** | **24.42** |
| `HintUNet` + 5 oracle hints (checkpoint-selection budget) | 7.5% | 0.0262 | 24.27 |

- **Hints are effective:** with just 1 hint (~1.6% of pixels) PSNR rises `+0.38 dB`; with 6 hints
  (~9.3% coverage) it reaches **24.42 dB**, i.e. **+1.27 dB** and **-16.4% L1** over the Stage 1
  baseline (`0.0254` vs `0.0304`).
- **Automatic mode is not sacrificed:** with an empty hint map the fine-tuned checkpoint scores
  23.34 dB / 0.0298, slightly **better** than Stage 1 (23.15 dB / 0.0304) and Stage 2 (22.89 dB /
  0.0309). Fine-tuning with a 15% no-hint probability kept the automatic path strong.
- **Progression:** hinted PSNR rose from 23.44 dB after epoch 1 to 24.27 dB at epoch 9; no-hint PSNR
  stayed between 22.96 and 23.34 dB across all 10 epochs. The executed notebook contains the
  per-epoch logs, loss/validation curves, sample grids and the final held-out visual grid
  (input / oracle hints / automatic / guided / ground truth), showing wrong hues corrected without
  broken line art.

### Using hint-guided colorization

- **In the Streamlit app:** install `checkpoints/manga_colorizer_hint_final.pth` (downloaded from
  the Kaggle run above) in `checkpoints/`. The app detects 7-channel checkpoints automatically:
  choose the hint checkpoint in the **Colorize** tab, upload a panel, pick a hint color and brush
  size, paint a few dabs on the canvas, then click **Colorize Image**. Leave the canvas empty for
  automatic mode; **Compare Both** applies hints to Pix2Pix only (the Autoencoder ignores them).
- **In Python / the notebook:** a hint map is a normal RGBA `PIL.Image` where `alpha > 0.5` marks a
  hinted pixel and transparent pixels mean "no hint". In the notebook, section 9 shows
  `colorize_with_hints(image, hint_map, generator, device)`; in the app package,
  `colorize_pil(image, model, device, hint_map=hint_map)` handles both `UNet` and `HintUNet`
  checkpoints (`HintUNet` is selected automatically by `load_model_for_inference`).
- **Re-running the notebook on Kaggle:** create a notebook with GPU + internet, attach a dataset
  containing `pretrained_generator.pth` (for example the Stage 1 checkpoint dataset used by the
  executed run), upload `hint_colorization.ipynb`, and run all cells. It writes
  `checkpoints/manga_colorizer_hint_final.pth`, `outputs/training_metrics.json`,
  `outputs/visualizations/` and `outputs/demo/` (the executed run writes ~4.7 GB of dataset pairs to
  RAM first, about 20 minutes on Kaggle).

**Limitations:** hints only help when the user paints them; automatic mode still has the usual
semantic ambiguity. The reported numbers use oracle hints (ground-truth-colored ellipses), while
the app paints one color per stroke, so real-user gains depend on where and how carefully dabs are
placed. Hint shapes in training are ellipses with base radii of `1.5%–14%` of the image width
(scaled `0.7–1.5×` independently per axis) and outputs are still 256×256 internally, so very thin
or high-resolution details are limited. Larger or varied hint shapes, chroma/GAN losses during hint
fine-tuning, longer training, or a diffusion-based colorizer are natural next steps.

---

## Autoencoder Baseline

[`autoencoder_baseline.ipynb`](autoencoder_baseline.ipynb) is a lightweight comparison notebook
using the same dataset and streaming loader with a plain Encoder–Decoder autoencoder:

| | Autoencoder baseline | Pix2Pix (`manga_colorization.ipynb`) |
|---|---|---|
| **Model** | Encoder–Decoder, no skip connections (~5.5M parameters) | UNet generator (~31M) + PatchGAN discriminator (~2.8M) |
| **Loss** | L1 pixel loss only | L1 + VGG19 perceptual (Stage 1), then L1 + LSGAN (Stage 2) |
| **Training** | 10 epochs, single stage | 30 pretraining + 8 adversarial epochs, full training split, AMP + EMA |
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
- **Loading:** `datasets.load_dataset(..., split="train", streaming=True)`; the notebook streams all
  pairs once into a compact in-RAM `uint8` cache (~4.7 GB) and separates 10,920 training pairs from
  1,000 held-out validation pairs with seed `42`

> The dataset contains One Piece manga panels (© Eiichiro Oda / Shueisha) and is intended for
> research and educational use. Review the dataset card and respect the original copyrights.

---

## Getting Started

### Kaggle (recommended)

1. Create a new Kaggle notebook and enable a GPU (`T4`). The executed reference run is public at
   [`ahmedmousa44/manga-colorization-with-pix2pix`](https://www.kaggle.com/code/ahmedmousa44/manga-colorization-with-pix2pix).
2. Upload `manga_colorization.ipynb` and run all cells.
3. Checkpoints and visualizations are written under `checkpoints/` and `outputs/` in the working directory.
4. For hint-guided colorization, open [`manga_colorization-with-color-hints`](https://www.kaggle.com/code/ahmedmousa44/manga-colorization-with-color-hints)
   (or upload `hint_colorization.ipynb`), attach a dataset containing `pretrained_generator.pth`,
   and run all cells.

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
It uses the same architectures, losses, checkpoint formats and output folders as the notebooks,
and works with the Kaggle checkpoint directly. Its Full training preset follows the notebook's
30 + 8 epoch schedule and normalized VGG19 loss, training from a configurable RAM cache
(default 1,000 pairs); for the exact full-dataset run (10,920 train / 1,000 held-out validation,
AMP, cosine LR and EMA) execute `manga_colorization.ipynb` on a GPU.

```bash
pip install -r requirements-app.txt
python -m streamlit run app.py
```

On Windows you can also double-click [`run_app.bat`](run_app.bat), which checks dependencies and
opens the app at <http://localhost:8501>.

| Tab | What it does |
|---|---|
| 🎨 **Colorize** | Upload a B&W (or any) image, pick a checkpoint, colorize it with LAB luminance preservation (sharp line art), paint optional color hints when a hint-guided checkpoint is selected, compare Pix2Pix vs Autoencoder, and download the colored PNG |
| 🚀 **Train** | Train Pix2Pix (Stage 1 + Stage 2) or the Autoencoder baseline, with live loss charts, progress bars, sample grids and checkpoints |
| 📊 **Evaluate & Compare** | Compute L1 loss and PSNR on a separate stream of panels, compare both models, view sample grids and save a JSON report |
| 📁 **Results & Checkpoints** | List discovered checkpoints and browse saved result grids, loss plots and inference outputs |

**Using the Kaggle checkpoint.** Checkpoints are discovered automatically from
`checkpoints/` (Pix2Pix / pretraining / hint-guided) and `checkpoints_autoencoder/` (Autoencoder).
Put the file downloaded from the Kaggle run at `checkpoints/manga_colorizer_pix2pix_final.pth` and,
for hint-guided colorization, `checkpoints/manga_colorizer_hint_final.pth` (a manual path can also
be typed in the checkpoint selector). The lightweight final checkpoints store the generator weights
under `generator` together with `metrics`, `history` and `config`; the loader also accepts Stage 1
`model_state_dict` and older full Pix2Pix checkpoint formats, and detects a 7-channel hint-guided
generator automatically. Checkpoints and outputs are git-ignored and are not committed to the
repository.

**Color hints in the app.** The Colorize tab checks the selected checkpoint's first convolution:
if it expects 7 input channels (`HintUNet`), it shows a **Hint color** picker, a **Brush size**
slider and a square canvas ([`manga_app/hint_canvas/index.html`](manga_app/hint_canvas/index.html),
a local Streamlit component with Undo/Clear). Paint a few dabs, then colorize; leaving the canvas
empty runs the same checkpoint in automatic mode. Changing the uploaded image resets the strokes.
In **Compare Both**, hints guide Pix2Pix while the Autoencoder ignores them. Plain 3-channel
Pix2Pix checkpoints keep the original UI with no canvas.

**Quick test vs Full training.** The app defaults to a **Quick test** preset so everything can be
verified on a CPU in seconds:

| | Quick test | Full training |
|---|---|---|
| **Pix2Pix** | 1 pretrain + 1 GAN epoch, batch 2, cache 8, 1 batch/epoch, VGG disabled | 30 pretrain + 8 GAN epochs, batch 16, cache 1000 (configurable), all batches, `VGG_WEIGHT=0.03` (ImageNet-normalized VGG19) |
| **Autoencoder** | 2 epochs, batch 4, cache 16, 2 batches/epoch | 10 epochs, batch 16, cache 1000, all batches |
| **Evaluation** | 16 images, batch 8, 2 batches | 200 images, batch 16, up to 20 batches |
| **Data source** | Hugging Face **rows API** (small JSON pages + images, ready in seconds) | Classic `datasets` **streaming** (same as notebooks; waits for a ~500 MB parquet shard) |

- Quick test is a pipeline smoke test, **not** a quality run — use Full training on a GPU for real
  results, or run the full-dataset notebook. The source selector lets you mix presets (for example, Full settings with the rows API).
- Full Pix2Pix training downloads the pretrained VGG19 weights on first use (handled by `torchvision`).
  The app's Full preset trains from its RAM cache, so increase the cache size if you want more
  unique pairs per epoch; the flagship 10,920/1,000 held-out split lives in the notebook.
- For crisp line art, **Colorize** returns the final image with the input's LAB luminance channel
  and the model's predicted color channels (this applies to both models); evaluation and sample
  grids still report raw model outputs for honest L1/PSNR numbers.
- Hint-guided colorization uses the same luminance-preserving post-process after the 7-channel
  `HintUNet` forward pass; hint RGB is converted to `[-1, 1]` and multiplied by the stroke mask,
  matching the training tensor layout (`grayscale RGB + hint RGB × mask + mask`).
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
| 1. Setup | Installs `datasets` / `huggingface_hub` if missing, imports libraries, selects GPU |
| 2. Configuration | Dataset, full RAM cache size, validation split, epochs, learning rates and loss weights in one place |
| 3. Dataset | Streams all 11,920 pairs once into a compact `uint8` RAM cache, sets aside 1,000 held-out validation pairs, previews examples and builds `DataLoader`s |
| 4. Model architecture | `UNet` generator and `PatchGANDiscriminator` |
| 5. Losses & criterion | ImageNet-normalized `VGGPerceptualLoss`, L1, LSGAN |
| 6. Training | Stage 1 pretraining (30 epochs) and Stage 2 Pix2Pix fine-tuning (8 epochs) with AMP, cosine LR, gradient clipping, EMA and best-validation checkpoints |
| 7. Evaluation | Held-out L1 and PSNR for Stage 1 and final Stage 2, plus a raw vs luminance-preserved prediction grid |
| 8. Inference demo | Load the final checkpoint and colorize an image path or an uploaded file with luminance-preserving output |
| 9. Export | Optional upload of the final checkpoint to the Hugging Face Hub |

### Key configuration

| Parameter | Default | Description |
|---|---|---|
| `IMAGE_SIZE` | `256` | Square resize applied to inputs and targets |
| `BATCH_SIZE` | `16` | Training batch size |
| `TOTAL_SAMPLES` | `11920` | Pairs streamed once into the compact `uint8` RAM cache (~4.7 GB) |
| `VAL_SAMPLES` | `1000` | Random held-out validation pairs (never trained on) |
| `SEED` | `42` | Seed for the split and training reproducibility |
| `PRETRAIN_EPOCHS` | `30` | Stage 1 epochs (L1 + perceptual loss) |
| `GAN_EPOCHS` | `8` | Stage 2 epochs (Pix2Pix adversarial training) |
| `LR_G` / `LR_D` | `2e-4` / `1e-4` | Generator / discriminator learning rates (cosine decay) |
| `LAMBDA_PIXEL` / `LAMBDA_GAN` | `120` / `1` | Loss weights for Stage 2 |
| `VGG_WEIGHT` | `0.03` | Weight of the ImageNet-normalized VGG19 perceptual loss in Stage 1 |
| `EMA_DECAY` | `0.999` | Generator weight EMA decay (with warmup); EMA weights are validated and saved |
| `USE_AMP` | `True` | Mixed-precision training when CUDA is available |
| `GRAD_CLIP` | `5.0` | Gradient-norm clipping for both stages |

The previous shorter run (5 pretraining + 10 GAN epochs over 1,000-image cache windows) is
superseded by this full-data recipe; see [Latest Full-Data Pix2Pix Run](#latest-full-data-pix2pix-run).

### Hint-guided notebook (`hint_colorization.ipynb`)

This notebook documents the [hint-guided fine-tune](#hint-guided-colorization-fixing-wrong-hues)
end to end and is committed with its executed Kaggle T4 outputs.

| Section | What it does |
|---|---|
| 1. Setup | Ensures `datasets` / `huggingface_hub` are available, imports libraries, selects GPU |
| 2. Configuration | Dataset, split, hint sampling, fine-tuning hyperparameters and auto-discovery of `pretrained_generator.pth` under `/kaggle/input` |
| 3. Dataset | Same full RAM cache and 10,920 train / 1,000 held-out split (seed 42) as the main notebook |
| 4. Color hints | Random ellipse hint sampler (`sample_hint_mask`, `build_hint_inputs`), hint overlay preview and coverage stats |
| 5. Model | `UNet` + `HintUNet` (7 input channels) initialized from Stage 1 with zeroed hint channels; zero-hint sanity check |
| 6. Losses & fine-tuning helpers | VGG19 perceptual loss, EMA, hint-aware train/eval loops, 5-column hint grids and loss/validation curves |
| 7. Hint fine-tuning | 10 epochs with per-epoch automatic + hinted validation; best EMA weights by hinted PSNR saved as `hint_best.pth` |
| 8. Held-out evaluation | 0/1/3/6-hint held-out table, `manga_colorizer_hint_final.pth`, `training_metrics.json` and the final hint grid |
| 9. Inference with an RGBA hint map | `colorize_with_hints(image, hint_map, ...)` demo that saves an RGBA hint map and its guided output |

| Parameter | Value | Description |
|---|---|---|
| `HINT_EPOCHS` | `10` | Fine-tuning epochs starting from the Stage 1 best EMA generator |
| `LR` / `LR_MIN` | `2e-4` / `1e-5` | Peak cosine-annealed learning rate and minimum |
| `VGG_WEIGHT` | `0.03` | ImageNet-normalized VGG19 perceptual loss weight |
| `NO_HINT_PROB` | `0.15` | Fraction of training images with all-zero hints (preserves automatic mode) |
| `MAX_STROKES` | `8` | Maximum random ellipse dabs per training image (1–8) |
| `VAL_HINT_STROKES` | `5` | Oracle hint budget used for validation and checkpoint selection |
| `HINT_SEED` | `2026` | Fixed seed for deterministic validation hints |

---

## Repository Structure

```text
.
├── app.py                      # Local Streamlit Studio app (colorize + hint canvas / train / evaluate / results)
├── manga_app/                  # Reusable app package
│   ├── config.py               # Paths, defaults, device selection
│   ├── models.py               # UNet, HintUNet (7-channel hint-guided UNet), PatchGAN, Autoencoder
│   ├── data.py                 # Streaming dataset, rows API source, RAM cache, DataLoader
│   ├── training.py             # Losses, train/eval loops, checkpoint save/load/backup, hint detection
│   ├── imaging.py              # PIL/tensor helpers, hint stroke rasterization, inference, grids, plots
│   ├── inference.py            # Checkpoint loading (auto-detects 3- or 7-channel generators)
│   └── hint_canvas/index.html  # Streamlit custom component: brush canvas for painting color hints
├── run_app.bat                 # Windows launcher for the Streamlit app
├── requirements.txt            # Core notebook/app dependencies
├── requirements-app.txt        # Core requirements + Streamlit
├── manga_colorization.ipynb    # Full Pix2Pix training + evaluation + inference notebook
├── hint_colorization.ipynb     # Hint-guided fine-tuning (7-channel HintUNet) with executed Kaggle outputs
├── autoencoder_baseline.ipynb  # L1-only Encoder–Decoder autoencoder baseline
├── trials.ipynb                # Runnable 11-version benchmark (v1–v11) executed on Kaggle T4
├── .gitignore                  # Ignores checkpoints, outputs, caches and secrets
└── README.md
```

---

## Notes & Next Steps

- All four notebooks (`manga_colorization.ipynb`, `hint_colorization.ipynb`,
  `autoencoder_baseline.ipynb`, `trials.ipynb`) are committed **with their actual executed outputs**
  so they read directly on GitHub without running them first. The training notebooks contain the
  full Kaggle GPU runs (training logs, loss curves, sample grids and evaluation results);
  `trials.ipynb` contains the executed 11-trial benchmark (trial logs, results tables, metric charts
  and prediction grids). Checkpoints and generated output folders stay out of Git. To stay below
  GitHub's 10 MB notebook rendering limit, their embedded PNG figures are stored as high-quality
  JPEG at the original resolution; code, logs, metrics and execution counts are unchanged
  (`manga_colorization.ipynb` ~4.4 MB, `hint_colorization.ipynb` ~3.8 MB, `trials.ipynb` ~1.4 MB
  after compression).
- **Checkpoints:** the final checkpoints are lean: generator weights under `generator` plus
  `history`, `metrics` and `config`. `manga_colorizer_pix2pix_final.pth` is the Stage 2 Pix2Pix
  generator (3 input channels); `manga_colorizer_hint_final.pth` is the hint-guided `HintUNet`
  (7 input channels: grayscale RGB + hint RGB + hint mask). `pretrained_generator.pth` stores the
  best Stage 1 EMA weights under `model_state_dict`; `pix2pix_best.pth` stores the best Stage 2 EMA
  weights; `hint_best.pth` stores the best hint fine-tune EMA weights. All live under `checkpoints/`
  (ignored by Git); `load_model_for_inference` auto-detects which generator architecture a
  checkpoint needs.
- **Hint maps:** `manga_app/imaging.py` provides `strokes_to_hint_image` (normalized brush strokes →
  RGBA map), `hint_channels_from_image` (RGBA map → 4-channel hint tensor) and
  `colorize_pil(..., hint_map=...)`; `HintUNet` accepts `(x, hint)` and treats a missing hint as
  zeros, which is exactly the automatic mode.
- **Resuming:** set the checkpoint path and call `load_generator()` (supports both the Stage 1
  `model_state_dict` format and the Stage 2 `generator` format).
- **Luminance-preserved inference:** `preserve_input_luminance()` (notebook) and
  `preserve_input_luminance()` in [`manga_app/imaging.py`](manga_app/imaging.py) convert the input
  and model output to CIELAB, keep the input `L*` channel and merge it with the predicted `a*`/`b*`
  channels. This keeps line art crisp; raw outputs are still used for L1/PSNR.
- **Hugging Face upload:** the optional upload cell targets `ahmedmousa44/manga-colorizer` and only
  runs when `HF_TOKEN` is available (environment variable or a Kaggle notebook secret); otherwise it
  skips safely. **Never hardcode tokens in a notebook.**
- **Improving color quality further:** hint guidance now solves the controllable wrong-hue case;
  remaining ideas are larger/more varied hint shapes (lines or masks rather than ellipses), adding
  chroma or adversarial losses during hint fine-tuning, longer fine-tuning or higher-resolution
  hint propagation, tuning the L1/adversarial/VGG weights, trying attention or UNet++ generators,
  replacing BatchNorm with InstanceNorm, or training at higher resolution with patch-based
  discrimination and exploring diffusion-based colorizers.
- **Beyond PSNR/L1:** add FID, a color-consistency metric, or a human preference study for a fuller
  evaluation of colorization quality; for hint guidance, evaluate with real user-drawn strokes as
  well as oracle hints.
