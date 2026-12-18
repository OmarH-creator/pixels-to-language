# Image Colorization

Turns grayscale bird photos back into colour. The classification encoder (`BaselineCNN`, trained from scratch) is reused as the backbone of a U-Net.

## Overview

```text
colour photo ──► grayscale copy ──► frozen encoder stages ──► feature maps (skip connections)
                                                                     │
                                                                     ▼
                                                           U-Net decoder (trained)
                                                                     │
                                                                     ▼
                              grayscale + predicted colour change ──► coloured photo
                                                                     │
                                                    compared with the original: PSNR, MAE
```

- **Data**: every photo gives a training pair: its grayscale version (the average of R, G and B) as input, and the original colour photo as the target.
- **Encoder**: the five stages of the trained classification CNN, frozen, so colorization never changes the shared backbone.
- **Decoder**: four upsampling blocks, each merged with the matching encoder stage (U-Net skip connections). The output is the colour change added to the grayscale photo, starting at zero, so an untrained model already equals the grayscale baseline.
- **Training**: L1 loss (MAE) with Adam. Only the decoder (about 3.1M parameters) is trained; the epoch with the best validation PSNR is kept.

| Part | File |
| --- | --- |
| Grayscale / colour pairs | `src/data/color_dataset.py` |
| Model | `src/models/color_unet.py` |
| PSNR and MAE | `src/evaluation/metrics.py` |
| Training, scoring, single-photo prediction | `src/training/train_color.py` |
| Preview images and training curves | `src/visualization/color_preview.py` |
| Settings | `configs/color.yaml` |

## Requirements

Neither is stored in Git:

1. The prepared photos in `classification_data_square_288/` (see the README, section 2).
2. The trained classification encoder at `outputs/square_288_400_wd005/best.pt` (set by `bird_checkpoint` in `configs/color.yaml`).

## Commands

**Quick check** on 10 photos per split for 2 epochs:

```bash
python -m src.cli train --task colorization --config configs/color.yaml --limit 10 --epochs 2
```

**Full training** (settings in `configs/color.yaml`):

```bash
python -m src.cli train --task colorization --config configs/color.yaml
```

Each run prints its folder, e.g. `outputs/colorization/run_20261218-223000/`. Use it as `<run>` below.

**Score** on the validation or test photos:

```bash
python -m src.cli eval --task colorization --config configs/color.yaml --checkpoint outputs/colorization/<run>/best.pt --split val
python -m src.cli eval --task colorization --config configs/color.yaml --checkpoint outputs/colorization/<run>/best.pt --split test
```

**Colour one photo:**

```bash
python -m src.cli predict --task colorization --image path/to/bird.jpg --checkpoint outputs/colorization/<run>/best.pt
```

This writes `<run>/predictions/<name>_colour.png` and `<name>_compare.png` (grayscale | ours | original). The photo is resized to a square like the training photos, so a photo cropped around the bird works best.

Training and scoring can also be run as `python -m src.training.train_color` (with `--eval <checkpoint>` for scoring).

**On Google Colab:** `notebooks/colouring_colab.ipynb` runs the same commands on a T4 GPU (about 25–35 minutes for 20 epochs). Upload `pixels-to-language.zip` (this repository), `classification_data_square_288.zip` and `best.pt` through the Files panel, then run all cells. It downloads the results as `colorization_results.zip`.

## Metrics

Scores are computed over every photo of the chosen split.

- **PSNR** (Peak Signal-to-Noise Ratio, in dB): how close the coloured photo is to the original. Higher is better.
- **MAE** (Mean Absolute Error): the average colour difference per pixel, on a 0–1 scale. Lower is better.
- **Grayscale baseline**: the grayscale photo copied into R, G and B, scored with the same metrics. The model is useful only if it beats this baseline.

## Experiment Tracking

Every training run is kept in its own folder, so no run overwrites another:

```text
outputs/colorization/
├── runs.csv                     one row per finished run: settings and best scores
└── run_<date-time>[_limitN]/    "_limitN" marks a run on N photos per split
    ├── config.yaml              settings the run actually used
    ├── history.csv / .json      loss, PSNR and MAE per epoch
    ├── curves.png               training vs. validation curves
    ├── best.pt                  best validation PSNR (includes its settings)
    ├── previews/                grayscale | ours | original, refreshed on each improvement
    ├── scores_<split>.csv/.json written by eval
    ├── previews_<split>/        written by eval
    └── predictions/             written by predict
```

To compare runs, use their rows in `runs.csv` and their `config.yaml` files.
