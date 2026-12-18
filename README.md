# From Pixels to Language

An end-to-end multimodal deep learning project on the **CUB-200-2011** birds dataset (200 species, 11,788 photos, ten human-written captions per photo). One CNN encoder, trained from scratch, is the backbone of three tasks:

1. **Classification**: recognise the bird species, with Grad-CAM to show where the model looks.
2. **Colorization**: turn grayscale bird photos back into colour.
3. **Captioning**: generate a sentence that describes the bird.

**Classification results**

| Model | Validation accuracy | Test accuracy |
| --- | --- | --- |
| Our CNN, trained from scratch (`BaselineCNN`) | 69.6% | 71.5% |
| ImageNet-pretrained ResNet-18, fine-tuned | 65.0% | 64.8% |

---

## 1. Environment Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- An NVIDIA GPU with CUDA is recommended; everything also runs on the CPU, much more slowly.

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository_url>
   cd pixels-to-language
   ```

2. **Install PyTorch:**
   - **NVIDIA GPU (CUDA):**
     ```bash
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
     ```
   - **CPU only:**
     ```bash
     pip install torch torchvision
     ```

3. **Install the project dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Check the installation:**
   ```bash
   python -c "import torch; print('PyTorch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
   ```

---

## 2. Dataset Preparation

1. Download **CUB-200-2011** (`CUB_200_2011.tgz`, about 1.1 GB) from the [official page](https://www.vision.caltech.edu/datasets/cub_200_2011/) and extract it into the repository root:
   ```text
   pixels-to-language/
   └── CUB_200_2011/
       ├── images/
       ├── images.txt
       ├── bounding_boxes.txt
       └── train_test_split.txt
   ```
2. Prepare the photos:
   ```bash
   python -m src.data.preprocess
   ```
   This crops a square around each bird (from the bounding boxes), resizes it to 288 × 288, removes the known duplicate image, keeps the official test split, and holds out 6 training photos per species for validation:
   ```text
   classification_data_square_288/
   ├── train/   (4,793 images across 200 species)
   ├── val/     (1,200 images across 200 species)
   └── test/    (5,794 images across 200 species)
   ```
   It takes about 3 minutes on a laptop CPU. See [`PREPROCESSING.md`](PREPROCESSING.md) for the cleaning decisions.

3. For captioning, put the human captions (`cvpr2016_cub/`, from Reed et al., 2016) in the repository root and clean them:
   ```bash
   python -m src.data.clean_captions
   ```

### Run the final models (no training, no dataset needed)

1. Download the `final_models` folder from the project's Google Drive link and put it in the repository root:
   ```text
   pixels-to-language/
   └── final_models/
       ├── classification.pt   # species (25-layer CNN, 71.5% test accuracy)
       ├── colorization.pt     # grayscale -> colour (U-Net)
       └── captioning.pt       # sentence (LSTM with attention)
   ```
2. From the repository root, run any bird photo (`.jpg`) through the three tasks:
   ```bash
   python -m src.cli predict --task classification --image path/to/bird.jpg
   python -m src.cli predict --task colorization  --image path/to/bird.jpg
   python -m src.cli predict --task caption       --image path/to/bird.jpg
   ```
   - Classification prints the top 5 species with their chances.
   - Colorization saves `final_models/predictions/<photo>_compare.png` (grey | ours | real).
   - Captioning prints one sentence.

Works best when the bird is large and near the centre of the photo: the models were trained on square crops around the bird.

### Trained weights for the scripts

Evaluation, Grad-CAM, training colorization and captioning read the encoder from `outputs/square_288_400_wd005/best.pt`. To run them, copy `final_models/classification.pt` to that path.

---

## 3. Classification

### Train the CNN from scratch

```bash
python -m src.training.train
```

Uses the GPU when available. Saves the best checkpoint (by validation accuracy) to `outputs/baseline/best.pt`, the per-epoch history to `outputs/baseline/history.json`, and the learning curves to `outputs/training_curves.png`.

### Evaluate

```bash
# Test accuracy and average per-species accuracy of the final model
python -m src.evaluation.Evaluate_test

# Validation accuracy with bird crops vs. full photos (centre square, squeezed)
python -m src.evaluation.Evaluate_nobox
```

### Grad-CAM

```bash
python -m src.visualization.gradcam
```

Draws heatmaps for 8 correct and 8 wrong predictions on validation photos and saves them to `outputs/gradcam/gradcam_16.png`.

### Transfer learning (ResNet-18 / 34 / 50)

```bash
python -m src.cli train --task classification --config configs/cls_transfer.yaml
python -m src.cli predict --task classification --image path/to/bird.jpg --checkpoint outputs/classification/resnet18/best.pt
```

`configs/cls_transfer.yaml` chooses the backbone (`resnet18`, `resnet34` or `resnet50`) and reads photos from `data_dir`. The reported ResNet-18 results come from `notebooks/transfer_learning.ipynb`, which trains on full photos from the Hugging Face copy of the dataset.

---

## 4. Image Captioning

The frozen encoder turns a photo into 81 regions × 512 numbers. An LSTM decoder with attention then writes the caption one word at a time, looking at the regions again before every word.

### Prepare the data (once)

Needs `cvpr2016_cub/` in the repository root and the trained encoder at `outputs/square_288_400_wd005/best.pt`.

```bash
python -m src.data.preprocess
python -m src.data.clean_captions
python -m src.data.save_grids
```

### Train

```bash
python -m src.cli train --task caption --config configs/caption_attention.yaml
python -m src.cli train --task caption --config configs/caption_lstm.yaml
```

The first is the final model, the second is the same decoder without attention. Every epoch is kept in `versions/`; `best.pt` is the one with the lowest validation loss. Set `compare_photos: false` in `caption_lstm.yaml` for the first LSTM we trained.

### Predict

```bash
python -m src.cli predict --task caption --image path/to/bird.jpg
```

### Score and inspect

```bash
python -m src.evaluation.caption_report --split val
python -m src.evaluation.caption_looks
```

`caption_report` saves the scores, every caption, and good and bad examples. `caption_looks` draws where the decoder looked for each word.

### Results on the 5,794 test photos

| Model | BLEU-4 | ROUGE-L | Colour check | Different captions |
| :--- | :--- | :--- | :--- | :--- |
| One fixed sentence for every photo | 0.606 | 0.717 | 0.519 | 1 |
| LSTM, first run | **0.624** | **0.727** | 0.590 | 44 |
| LSTM, `compare_photos: true` | 0.477 | 0.613 | 0.582 | 505 |
| **LSTM with attention (final)** | 0.500 | 0.616 | **0.666** | **718** |

The colour check is the share of named colours (such as "red belly") that a person also gave to that body part. BLEU-4 and ROUGE-L reward repeating the most common sentence: a fixed sentence that ignores the photo scores higher than the final model. The first run was kept by its average validation score, the other two by validation loss.

---

## 5. Colorization

Turns grayscale bird photos back into colour. The trained classification encoder reads the grey photo (frozen), and a U-Net decoder predicts the colours. Scored with PSNR and MAE against the original photo. Full guide: [`COLORING.md`](COLORING.md).

```bash
# Train (each run gets its own folder under outputs/colorization/)
python -m src.cli train --task colorization --config configs/color.yaml

# Score a run on the test photos
python -m src.cli eval --task colorization --config configs/color.yaml --checkpoint outputs/colorization/<run>/best.pt --split test

# Colour one photo
python -m src.cli predict --task colorization --image path/to/bird.jpg --checkpoint outputs/colorization/<run>/best.pt
```

---

## 6. Model Comparison

Compares our models with ready-made ones on the same test photos and the same scores: BLIP for captions, Zhang et al. (ECCV 2016) for colorization. Results and discussion: [`COMPARISON.md`](COMPARISON.md).

```bash
python compare_blip.py    # captions: BLEU-4, ROUGE-L
python compare_color.py   # colorization: PSNR, MAE
```

---

## 7. Experiment Tracking (MLflow)

Copies every finished run (classification, colorization, captioning) from `outputs/` into one MLflow dashboard. Nothing is trained again, and running it twice is safe.

```bash
python -m src.evaluation.replay_to_mlflow
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db
```

Then open http://localhost:5000.

---

## 8. Model Architecture Summary

| Model File | Class Name | Architecture | Parameters |
| :--- | :--- | :--- | :--- |
| `src/models/baseline_cnn_v1.py` | `BaselineCNN_V1` | 4-stage plain CNN, one convolution per stage, max pooling | ~440K |
| `src/models/baseline_cnn_v2_residual.py` | `BaselineCNN_V2_Residual` | 5-stage residual CNN, two convolutions per stage, up to 512 channels | ~5.0M |
| `src/models/baseline_cnn_v3_resnet18.py` | `BaselineCNN_V3_ResNet18` | 18 weighted layers, ResNet-18 basic blocks, stride-2 downsampling | ~2.85M |
| `src/models/baseline_cnn.py` | `BaselineCNN` | Final encoder: 25-layer 5-stage residual CNN (`[2,2,3,3,2]` blocks) + spatial attention pooling | ~12.8M |
| `src/models/color_unet.py` | `ColorUNet` | Frozen `BaselineCNN` stages + U-Net decoder for grayscale → colour | ~3.1M trained |
| `src/models/transfer.py` | `build_model` | ImageNet-pretrained ResNet-18 / 34 / 50 with a 200-class head | ~11.3M (ResNet-18) |
| `src/models/caption_decoder.py` | `CaptionDecoder` | LSTM (512) with word embeddings (256) and optional attention over 81 regions | ~4.3M with attention, ~3.0M without |

---

## 9. Repository Layout

```text
pixels-to-language/
├── configs/                      # Run settings + bird_species.txt (the 200 species names)
├── final_models/                 # The 3 final models from Drive (not committed)
├── notebooks/                    # Experiments: EDA, transfer learning, colorization on Colab
├── outputs/                      # Logs, curves, figures (model weights are not committed)
├── src/
│   ├── data/                     # Preprocessing and datasets
│   │   ├── preprocess.py
│   │   ├── clean_captions.py
│   │   ├── save_grids.py         # Frozen encoder output for every photo
│   │   ├── caption_dataset.py    # Word list and caption batches
│   │   ├── dataset.py
│   │   └── color_dataset.py      # Grayscale / colour pairs
│   ├── evaluation/               # Metrics and evaluation scripts
│   │   ├── Evaluate_test.py
│   │   ├── Evaluate_nobox.py
│   │   ├── caption_metrics.py    # BLEU-4, ROUGE-L, colour check
│   │   ├── caption_predict.py
│   │   ├── classify_predict.py   # Species for one photo
│   │   ├── caption_report.py
│   │   ├── caption_looks.py      # Where attention looked
│   │   ├── replay_to_mlflow.py   # Copies saved runs into MLflow
│   │   └── metrics.py            # Classification metrics, PSNR, MAE
│   ├── models/                   # From-scratch, transfer, captioning and colorization models
│   │   ├── baseline_cnn.py
│   │   ├── baseline_cnn_v1.py
│   │   ├── baseline_cnn_v2_residual.py
│   │   ├── baseline_cnn_v3_resnet18.py
│   │   ├── caption_decoder.py    # LSTM decoder and attention
│   │   ├── color_unet.py         # Frozen encoder + U-Net decoder
│   │   └── transfer.py
│   ├── training/                 # Training loops
│   │   ├── train.py
│   │   ├── caption_trainer.py
│   │   ├── caption_check.py      # Can it memorise 10 captions?
│   │   ├── train_color.py
│   │   └── trainer.py
│   ├── visualization/            # Grad-CAM, curves, colorization figures
│   │   ├── gradcam.py
│   │   ├── color_preview.py
│   │   └── curves.py
│   └── cli.py                    # Command line entry point
├── COLORING.md                   # Colorization guide
├── COMPARISON.md                 # Benchmarks against BLIP and Zhang
├── compare_blip.py               # Caption benchmark
├── compare_color.py              # Colorization benchmark
├── PREPROCESSING.md              # Data and caption preprocessing
├── requirements.txt
└── README.md
```
