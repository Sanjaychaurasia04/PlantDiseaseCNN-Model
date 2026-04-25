# 🌿 Plant Disease Detection — CNN from Scratch

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-.keras%20format-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

A custom Convolutional Neural Network trained from scratch to detect **38 plant diseases** across **14 crop species** — achieving ~90–94% validation accuracy on the New Plant Diseases Dataset.

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Model Architecture](#-model-architecture)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Training](#-training)
- [Results](#-results)
- [Outputs](#-outputs)
- [Inference](#-inference)
- [Configuration](#-configuration)
- [Requirements](#-requirements)
- [License](#-license)

---

## 🔍 Overview

This project builds and trains a **pure CNN model** (no transfer learning, no pretrained backbone) for multi-class plant disease classification. The goal is to produce a lightweight, production-ready `.keras` model file that can be easily hosted and served via an API or web application.

**Key highlights:**
- 4-block CNN with BatchNormalization and Dropout regularization
- Data augmentation to improve generalization
- Automatic dataset download via `kagglehub`
- Training callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- Saves full model as `.keras` (architecture + weights in one file)
- Also exports a `class_names.json` for inference mapping

---

## 📦 Dataset

**[New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)** by Samir Bhattarai on Kaggle.

| Property | Details |
|---|---|
| Total Images | ~87,000 |
| Number of Classes | 38 (disease + healthy combinations) |
| Crop Species | 14 (Apple, Corn, Grape, Tomato, Potato, etc.) |
| Image Format | RGB JPG, 256×256 |
| Split | Train / Validation (pre-split) |

The dataset covers diseases like Apple Scab, Black Rot, Powdery Mildew, Early Blight, Late Blight, and many more — plus healthy leaf classes for each crop.

> The dataset is downloaded automatically at runtime using `kagglehub`. No manual download required.

---

## 🧠 Model Architecture

A custom 4-block CNN built entirely with Keras Functional API.

```
Input (128×128×3)
      │
  ┌───▼────────────────────────────────────────┐
  │  Block 1 — Conv(32) → BN → ReLU ×2        │
  │             MaxPool(2×2) → Dropout(0.2)    │
  └───────────────────────────────────────────┘
      │
  ┌───▼────────────────────────────────────────┐
  │  Block 2 — Conv(64) → BN → ReLU ×2        │
  │             MaxPool(2×2) → Dropout(0.2)    │
  └───────────────────────────────────────────┘
      │
  ┌───▼────────────────────────────────────────┐
  │  Block 3 — Conv(128) → BN → ReLU ×2       │
  │             MaxPool(2×2) → Dropout(0.4)    │
  └───────────────────────────────────────────┘
      │
  ┌───▼────────────────────────────────────────┐
  │  Block 4 — Conv(256) → BN → ReLU ×2       │
  │             MaxPool(2×2) → Dropout(0.4)    │
  └───────────────────────────────────────────┘
      │
  GlobalAveragePooling2D
      │
  Dense(512) → BN → ReLU → Dropout(0.4)
      │
  Dense(38) → Softmax
```

Each convolutional block follows the pattern:
`Conv2D → BatchNorm → ReLU → Conv2D → BatchNorm → ReLU → MaxPool → Dropout`

**Design decisions:**
- **BatchNormalization** after every Conv layer for stable training across 38 classes
- **GlobalAveragePooling** instead of Flatten to reduce parameters and overfitting
- **Dropout rates increase with depth** (0.2 early, 0.4 deep) — lighter regularization where features are simpler
- **128×128 input** — balances spatial detail against training speed on GPU

---

## 📁 Project Structure

```
plant-disease-detection/
│
├── plant_disease_cnn.py        # Main training script
├── README.md                   # This file
│
├── outputs/                    # Generated after training
│   ├── plant_disease_model.keras   # Trained model (deploy-ready)
│   ├── class_names.json            # Label index → class name map
│   ├── training_curves.png         # Accuracy & loss plots
│   └── logs/                       # TensorBoard logs
│
└── requirements.txt            # Python dependencies
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/plant-disease-detection.git
cd plant-disease-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up Kaggle API credentials

To allow `kagglehub` to download the dataset, place your `kaggle.json` API key in:

```
~/.kaggle/kaggle.json        # Linux / macOS
C:\Users\<user>\.kaggle\kaggle.json   # Windows
```

You can download your `kaggle.json` from **Kaggle → Account → API → Create New Token**.

> **Running on Kaggle notebooks?** No setup needed — `kagglehub` works automatically.

---

## 🏋️ Training

Run the training script:

```bash
python plant_disease_cnn.py
```

What happens when you run it:

1. **Downloads** the dataset automatically via `kagglehub`
2. **Auto-locates** `train/` and `valid/` directories in the downloaded path
3. **Builds** the CNN model and prints the summary
4. **Trains** with augmentation, callbacks, and validation
5. **Saves** the best model as `plant_disease_model.keras`
6. **Exports** `class_names.json` for inference
7. **Plots** accuracy and loss curves
8. **Runs** a quick 5-sample inference test

### Training Callbacks

| Callback | Trigger | Action |
|---|---|---|
| `ModelCheckpoint` | Every epoch | Saves best model by `val_accuracy` |
| `ReduceLROnPlateau` | `val_loss` stalls for 3 epochs | Halves learning rate (min: 1e-6) |
| `EarlyStopping` | `val_accuracy` stalls for 7 epochs | Stops training, restores best weights |
| `TensorBoard` | Every epoch | Logs metrics + histograms |

### Monitor training with TensorBoard

```bash
tensorboard --logdir outputs/logs
```

---

## 📊 Results

| Metric | Value |
|---|---|
| Validation Accuracy | ~90–94% |
| Top-3 Accuracy | ~98%+ |
| Number of Parameters | ~3.5M |
| Input Size | 128×128×3 |
| Output Classes | 38 |

> Exact numbers depend on the number of epochs completed before early stopping.

### Training Curves

Training curves (accuracy and loss) are saved automatically to `outputs/training_curves.png` after each run.

---

## 💾 Outputs

After training, three files are saved to your working directory:

### `plant_disease_model.keras`
The full trained model in Keras v3 format — includes the architecture, weights, optimizer state, and training config. Load it anywhere with:

```python
import tensorflow as tf
model = tf.keras.models.load_model("plant_disease_model.keras")
```

### `class_names.json`
A list of all 38 class label strings in index order. Used to map prediction indices back to human-readable disease names:

```json
["Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", ...]
```

### `training_curves.png`
Side-by-side plots of training vs. validation accuracy and loss across all epochs.

---

## 🔬 Inference

Here is a minimal inference snippet to classify a new leaf image:

```python
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Load model and class names
model = tf.keras.models.load_model("plant_disease_model.keras")
with open("class_names.json") as f:
    class_names = json.load(f)

# Load and preprocess image
img = image.load_img("leaf.jpg", target_size=(128, 128))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)   # shape: (1, 128, 128, 3)

# Predict
predictions = model.predict(img_array)
predicted_class = class_names[np.argmax(predictions)]
confidence = np.max(predictions) * 100

print(f"Prediction : {predicted_class}")
print(f"Confidence : {confidence:.1f}%")
```

---

## ⚙️ Configuration

All key hyperparameters are defined at the top of `plant_disease_cnn.py` for easy tuning:

```python
IMG_SIZE    = (128, 128)   # Input resolution — increase to (224, 224) for better accuracy
BATCH_SIZE  = 32           # Reduce to 16 if GPU memory is limited
EPOCHS      = 30           # Max epochs — EarlyStopping will stop earlier if needed
LR          = 1e-3         # Initial learning rate for Adam optimizer
DROPOUT     = 0.4          # Dropout rate in deeper layers
```

**Tips:**
- Increase `IMG_SIZE` to `(224, 224)` for higher accuracy at the cost of longer training
- Decrease `BATCH_SIZE` to `16` if you hit OOM errors on limited GPU memory
- Increase `EPOCHS` to `50+` and let early stopping do its job

---

## 📦 Requirements

```
tensorflow>=2.10.0
kagglehub
numpy
matplotlib
```

Install all at once:

```bash
pip install tensorflow kagglehub numpy matplotlib
```

Or using the requirements file:

```bash
pip install -r requirements.txt
```

**`requirements.txt`:**
```
tensorflow>=2.10.0
kagglehub>=0.2.0
numpy>=1.23.0
matplotlib>=3.6.0
```

---

## 🌱 Supported Crops & Diseases

The model classifies across 38 categories covering the following crops:

`Apple` · `Blueberry` · `Cherry` · `Corn (Maize)` · `Grape` · `Orange` · `Peach` · `Bell Pepper` · `Potato` · `Raspberry` · `Soybean` · `Squash` · `Strawberry` · `Tomato`

Each crop has one or more disease classes plus a `healthy` class.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

The dataset is provided by [Samir Bhattarai on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) under its own terms. Please review Kaggle's dataset license before commercial use.

---

## 🙏 Acknowledgements

- Dataset: [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) — Samir Bhattarai
- Original paper the dataset is based on: *"An open access repository of images on plant health to enable the development of mobile disease diagnostics"* — Hughes & Salathé (2015)
- Built with [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/)

---

<div align="center">
  Made with 🌿 for smarter agriculture
</div>
