# 🧠 Brain Tumor MRI Classification

A deep learning project that classifies brain tumors from T1-weighted MRI scans into four categories using two different architectures — a fine-tuned VGG16 and a custom-built GoogleNet (Inception v1) trained from scratch.

---

## 📌 Problem Statement

Brain tumor diagnosis from MRI scans is a time-consuming and highly specialized task. This project explores whether deep learning models can accurately classify tumor types from MRI images, potentially assisting radiologists in faster and more consistent diagnosis.

---

## 🗂️ Dataset — BRISC 2025

**BRISC 2025: Brain Tumor MRI Dataset for Segmentation and Classification**

> Published in *Scientific Data* (Nature Portfolio)  
> DOI: [10.1038/s41597-026-06753-y](https://doi.org/10.1038/s41597-026-06753-y)

| Property | Details |
|---|---|
| Total Images | 6,000 T1-weighted MRI scans |
| Classes | 4 (balanced) |
| Anatomical Planes | Axial, Coronal, Sagittal |
| Train Split | 5,000 images |
| Test Split | 1,000 images |
| Annotations | Pixel-wise segmentation masks validated by physicians and radiologists |

### Classes

| Class | Description |
|---|---|
| 🔴 **Glioma** | Tumors arising from glial cells; range from low-grade to aggressive glioblastoma |
| 🟠 **Meningioma** | Originate in the meninges; mostly benign and slow-growing |
| 🟢 **No Tumor** | No evidence of a brain tumor in the scan |
| 🔵 **Pituitary** | Benign adenomas in the pituitary gland; may affect hormone levels |

---

## 🏗️ Model Architectures

### 1. VGG16 — Transfer Learning

- Base model pre-trained on **ImageNet**
- Only **Block 5** convolutional layers fine-tuned; earlier layers frozen
- Custom classification head added on top:

```
GlobalAveragePooling2D
BatchNormalization
Dense(256, relu) → Dropout(0.4)
Dense(128, relu) → Dropout(0.4)
Dense(4, softmax)
```

- Data augmentation applied during training: random rotation, zoom, translation, contrast

### 2. Custom GoogleNet (Inception v1) — Trained from Scratch

A fully hand-coded implementation of the Inception v1 architecture with the following structure:

- **2 convolutional base blocks** with Batch Normalisation
- **9 Inception modules** in sequence
- Global Average Pooling → Dropout(0.4) → Softmax(4)

Each Inception module runs 4 parallel branches and concatenates their outputs:

```
Input ──┬── Conv 1×1 ──────────────────────────────┐
        ├── Conv 1×1 → Conv 3×3 ────────────────────┤ Concatenate
        ├── Conv 1×1 → Conv 5×5 ────────────────────┤
        └── MaxPool 3×3 → Conv 1×1 ─────────────────┘
```

---

## ⚙️ Training Setup

| Setting | Value |
|---|---|
| Image Size | 224 × 224 |
| Batch Size | 32 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Max Epochs | 50 |
| Learning Rate (GoogleNet) | 1e-4 |

### Callbacks

| Callback | Configuration |
|---|---|
| `EarlyStopping` | Monitors `val_loss`, patience = 10, restores best weights |
| `ModelCheckpoint` | Saves best model based on `val_loss` |
| `ReduceLROnPlateau` | Factor = 0.2, patience = 3, min_lr = 1e-6 |

---

## 📊 Results

| Model | Validation Accuracy |
|---|---|
| VGG16 (Transfer Learning) | — |
| Custom GoogleNet | **97.5%** |

---

## 🗃️ Project Structure

```
├── train.ipynb           # Training notebook (EDA, model training, evaluation)
├── best_model.keras      # Saved GoogleNet model weights
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- CUDA-compatible GPU (recommended for training)

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/brain-tumor-classification.git
cd brain-tumor-classification

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install tensorflow numpy matplotlib pillow kagglehub
```

### Run the Notebook

```bash
jupyter notebook train.ipynb
```

---

## 📦 Requirements

```
tensorflow>=2.15.0
numpy>=1.24.0
matplotlib>=3.7.0
Pillow>=10.0.0
kagglehub
```

---

## ⚠️ Disclaimer

This project is intended for **educational and research purposes only**. It is **not** a certified medical device and must not be used for clinical diagnosis or treatment decisions. Always consult a qualified physician or radiologist for medical advice.

---

## 📚 References

- Keras Documentation — [keras.io](https://keras.io)
- BRISC 2025 Dataset — [Scientific Data, Nature Portfolio](https://doi.org/10.1038/s41597-026-06753-y)
- Szegedy et al., *Going Deeper with Convolutions* (Inception v1), CVPR 2015
- Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition* (VGG), ICLR 2015