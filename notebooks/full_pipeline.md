# Pothole Detection – Full Pipeline Notebook

This notebook demonstrates the complete Data Science lifecycle.

> **Tip**: Convert this markdown to a Jupyter notebook or copy cells into `.ipynb`.

---

## 1. Setup & Imports

```python
import os
from pathlib import Path
import sys

# Project root
ROOT = Path("..").resolve()
sys.path.append(str(ROOT / "scripts"))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

print("Environment ready")
```

## 2. Data Collection

Download the dataset from Kaggle:

```bash
# Using Kaggle CLI (requires kaggle.json)
kaggle datasets download -d andrewmvd/pothole-detection -p data/raw --unzip
```

Or manually download and extract into `data/raw/`.

## 3. Preprocessing – Convert VOC → YOLO

```python
# Run from project root
!python scripts/01_convert_voc_to_yolo.py \
    --images_dir data/raw/images \
    --annotations_dir data/raw/annotations \
    --output_dir data/processed
```

## 4. Split Dataset

```python
!python scripts/02_split_and_prepare.py \
    --processed_dir data/processed \
    --output_dir data/processed \
    --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1
```

## 5. Visualize Samples

```python
from scripts.utils import list_images, parse_voc_annotation, draw_boxes
import random

img_dir = Path("../data/processed/images/train")
images = list_images(img_dir)[:6]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for ax, img_path in zip(axes.flat, images):
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Load corresponding YOLO label and draw (simplified)
    ax.imshow(img)
    ax.set_title(img_path.name)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

## 6. Model Building & Training

```python
!python scripts/03_train.py \
    --data data.yaml \
    --model yolov8s.pt \
    --epochs 50 \
    --batch 16 \
    --project results \
    --name yolov8s_pothole
```

## 7. Evaluation

```python
!python scripts/04_evaluate.py \
    --weights results/yolov8s_pothole/weights/best.pt \
    --data data.yaml \
    --split test
```

## 8. Prediction

```python
!python scripts/05_predict.py \
    --weights results/yolov8s_pothole/weights/best.pt \
    --source data/processed/images/test \
    --conf 0.25 \
    --save
```

## 9. Visualization / UI

```bash
streamlit run app/streamlit_app.py
```

---

## Discussion Points for Report

- Why YOLO over Faster R-CNN? (speed vs accuracy trade-off)
- Impact of data augmentation on small dataset
- Failure cases: shadows, wet roads, similar objects (manholes)
- Ethical considerations: false negatives in safety-critical systems
- Future work: multi-class, severity, edge deployment
