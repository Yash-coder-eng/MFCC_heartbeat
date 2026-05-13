# Heartbeat Sound Classification using 1-D CNN with MFCC + Grad-CAM

> Automatic cardiac auscultation classification into 5 classes using a sliding-window MFCC pipeline, noise robustness evaluation, and 1-D Grad-CAM interpretability.

---

## Overview

This project implements a deep learning pipeline for classifying heart sounds into five categories:

- **Normal**
- **Murmur**
- **Extrastole**
- **Extrahls**
- **Artifact**

Three key contributions distinguish this work from prior MFCC-CNN baselines:

1. **Sliding Window MFCC Extraction** — generates ~9 overlapping feature vectors per clip instead of one, effectively 11× data augmentation.
2. **Noise Robustness Evaluation** — structured Gaussian noise injection (σ = 0.0 → 0.05) on MFCC feature vectors.
3. **1-D Grad-CAM Interpretability** — per-class saliency maps over MFCC coefficient indices.

---

## Results

| Metric | Value |
|---|---|
| Accuracy | 83.66% |
| Precision (weighted) | 0.8695 |
| ROC-AUC | 0.9647 |
| MCC | 0.6924 |
| Cohen's Kappa | 0.6778 |

Accuracy degrades by only **0.16 percentage points** across all noise levels (σ = 0.0 to 0.05).

---

## Dataset

[Heartbeat Sounds — Kaggle](https://www.kaggle.com/datasets/kinguistics/heartbeat-sounds)

| Class | Clips |
|---|---|
| Normal | 409 |
| Murmur | 129 |
| Extrahls | 93 |
| Extrastole | 61 |
| Artifact | 40 |

All recordings are sampled at **22,050 Hz** and padded/truncated to **10 seconds**.

---

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

**Requirements** (add your own `requirements.txt`):
```
tensorflow
librosa
numpy
scikit-learn
matplotlib
```

---

## Usage

Open and run the Jupyter Notebook end-to-end:

```bash
jupyter notebook heartbeat_classification.ipynb
```

The notebook is structured as a single self-contained file with one inference cell at the bottom for evaluating new recordings.

---

## Model Architecture

Three-stage 1-D CNN:

```
Input (52, 1)
→ Conv1D(256, k=5) + MaxPool + BatchNorm
→ Conv1D(128, k=5) + MaxPool + BatchNorm
→ Conv1D(64,  k=5) + MaxPool + BatchNorm
→ GlobalMaxPooling1D
→ Dense(64, ReLU) + Dropout(0.3)
→ Dense(3, softmax)
```

- Optimizer: Adamax (lr = 1e-4)
- Loss: Categorical Cross-Entropy with class weights
- Training: EarlyStopping (patience=15), max 50 epochs

---

## Project Structure

```
├── heartbeat_classification.ipynb   # Main notebook
├── requirements.txt
├── data/                            # Place dataset here
└── outputs/
    ├── best_model.h5
    ├── confusion_matrix.png
    ├── gradcam_saliency.png
    └── noise_robustness_curve.png
```

---
