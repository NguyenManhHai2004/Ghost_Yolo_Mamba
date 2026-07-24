# 🥚 Mamba + GhostConv YOLOv10n — Egg Quality Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.3.x-blueviolet.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **A research project exploring State Space Model (Mamba) and Ghost Convolution integration into YOLOv10n for efficient, high-recall egg quality classification.**

---

## 📖 Overview

This project investigates whether combining **GhostConv** (lightweight feature extraction) with **MAMBA blocks** (state-space modeling for long-range spatial context) can improve YOLOv10n's accuracy-efficiency trade-off on a real-world binary detection task: distinguishing **good eggs** from **bad eggs**.

### Key Idea

- **GhostConv** → replaces standard convolutions in the backbone to reduce parameters & FLOPs
- **MAMBA** → SSM-inspired blocks inserted at P3/P4/P5 levels in the FPN neck to capture global context
- Together, they aim for better **recall** (fewer missed defective eggs) while keeping inference **fast enough for edge deployment**

---

## 📊 Results at a Glance

| Metric               | YOLOv10n (Baseline) | Mamba+Ghost (Ours) | Delta        |
|----------------------|---------------------|--------------------|--------------|
| **mAP@50**          | 86.68%              | **90.46%**         | **+3.78 pp** |
| **Recall**          | 74.83%              | **82.61%**         | **+7.78 pp** |
| Precision           | 94.73%              | 95.26%             | +0.53 pp     |
| mAP@50:95           | 78.56%              | 77.27%             | -1.29 pp     |
| Parameters          | 2.27 M              | 3.22 M             | +41.8%       |
| GFLOPs              | 6.5                 | 8.3                | +27.7%       |
| **FPS (A10G)**      | 125.7               | 118.6              | -5.9%        |

> **Takeaway**: The variant detects significantly more bad eggs (+5.2 pp mAP@50 on the `bad_eggs` class) with only a ~6% speed reduction — a worthwhile trade-off for quality-sensitive applications.

---

## 🏗️ Project Structure

```
Mamba_Ghost_Eggs/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
├── LICENSE                            # MIT License
│
├── models/                            # Custom PyTorch modules
│   ├── __init__.py
│   └── mamba.py                       # MAMBA block implementation (SSM-inspired)
│
├── configs/                           # YOLO model configuration YAMLs
│   ├── yolov10n.yaml                  # Baseline YOLOv10n config
│   └── mamba_ghost.yaml               # Variant: GhostConv backbone + MAMBA head
│
├── notebooks/                         # Experiment & analysis notebooks
│   └── yolov10n-mamba-comparing.ipynb # Full pipeline: train, eval, benchmark, visualize
│
├── scripts/                           # Utility scripts
│   └── eda.py                         # Exploratory data analysis on the Eggs dataset
│
├── data/                              # Dataset configuration
│   ├── data.yaml                      # YOLO dataset config (paths, classes)
│   ├── README.dataset.txt             # Dataset metadata
│   └── README.roboflow.txt            # Attribution
│
├── weights/                           # Trained model checkpoints
│   ├── mamba_ghost_best.pt            # Best Mamba+Ghost weights (~6.7 MB)
│   └── yolov10n_best.pt               # Best baseline weights (~5.7 MB)
│
└── assets/                            # Images & figures
    └── eda_eggs_4plots.png            # Dataset EDA visualization
```

---

## 🧠 MAMBA Block Architecture

The custom MAMBA module (`models/mamba.py`) implements a Fig. 4–inspired state-space-model block:

```
Input (B, C, H, W)
    │
    ├── proj_in: Conv2d 1×1 → hidden channels
    ├── LayerNorm (over channel dimension)
    │
    ├── Left branch ("SSM" path):       Right branch ("Copy" path):
    │   ├── DWConv1d(k=5)               ├── Gate → Sigmoid
    │   ├── Gate → Sigmoid              └── DWConv1d(k=3)
    │   └── DWConv1d(k=3)
    │
    ├── Element-wise sum (yL + yR)
    ├── proj_out: Conv2d 1×1 (zero-initialized)
    └── + Residual connection
```

Key design choices:
- **Depthwise 1D convolutions** serve as a lightweight SSM approximation (no full scan)
- **Zero-initialized output projection** ensures stable training (identity-function start)
- **Dual gating mechanism** selectively passes information through each branch

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/Mamba_Ghost_Eggs.git
cd Mamba_Ghost_Eggs
pip install -r requirements.txt
```

### 2. Dataset

Download the "Eggs" dataset from Roboflow:
```
https://universe.roboflow.com/tungtung/eggs-dvg7b/dataset/4
```
Place it under `data/` with the following structure:
```
data/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 3. Run EDA

```bash
python scripts/eda.py
```

### 4. Train & Evaluate

Open the experiment notebook:

```bash
jupyter notebook notebooks/yolov10n-mamba-comparing.ipynb
```

Or train via CLI:

```bash
# Train baseline
yolo detect train data=data/data.yaml model=configs/yolov10n.yaml epochs=100 batch=32

# Train Mamba+Ghost variant
yolo detect train data=data/data.yaml model=configs/mamba_ghost.yaml epochs=100 batch=32
```

### 5. Use the Custom MAMBA Module

```python
import sys
sys.path.append("models")
from mamba import MAMBA
import ultralytics.nn.tasks as ytasks
ytasks.MAMBA = MAMBA

# Now you can use mamba_ghost.yaml with Ultralytics
from ultralytics import YOLO
model = YOLO("configs/mamba_ghost.yaml")
```

---

## 📁 Dataset

The **Eggs** dataset (CC BY 4.0) contains:

| Split | Images | bad_eggs | good_eggs | Total Instances |
|-------|--------|----------|-----------|-----------------|
| Train | 1,321  | 842      | 895       | 1,737           |
| Valid | 164    | 97       | 98        | 195             |
| Test  | 147    | 66       | 97        | 163             |
| **Total** | **1,632** | **1,005** | **1,090** | **2,095** |

- Image size: 640×640 (stretch resized)
- Annotation format: YOLOv8 TXT (normalized coordinates)
- Classes: `0 = bad_eggs`, `1 = good_eggs`
- Source: [Roboflow Universe — tungtung/eggs-dvg7b](https://universe.roboflow.com/tungtung/eggs-dvg7b/dataset/4)

---

## 🔬 Experiment Details

### Hardware & Environment
- **GPU**: NVIDIA A10G (22 GB VRAM)
- **Framework**: Ultralytics 8.3.x, PyTorch 2.8.0
- **Input size**: 640×640

### Training Configuration (both models)
| Hyperparameter | Value |
|---------------|-------|
| Epochs | 100 |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | 0.003 (initial) → 0.001 (final), cosine schedule |
| Weight decay | 0.0003 |
| Warmup | 3 epochs |
| Augmentation | Mosaic, MixUp(0.2), HSV jitter, flip, scale, translate, shear |

### Reproducibility
- Fixed random seed: **42**
- `torch.backends.cudnn.deterministic = True`

---

## 📝 Citation & References

- YOLOv10: [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10)
- Ultralytics: [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- Mamba (SSM): [state-spaces/mamba](https://github.com/state-spaces/mamba)
- GhostNet: [huawei-noah/ghostnet](https://github.com/huawei-noah/ghostnet)
- Dataset: [Roboflow — Eggs Dataset v4](https://universe.roboflow.com/tungtung/eggs-dvg7b) (CC BY 4.0)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.  
The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

---

*Built as part of DSP391m — Fall 2025, FPT University.*
