# Pothole Detection System

**Complete LO6-Level Data Science Project**  
End-to-end Computer Vision pipeline for automatic pothole detection on road images.

**Lifecycle covered:**  
Data Collection → Preprocessing → Feature Extraction → Model Building → Evaluation → Prediction → Visualization / UI

---

## 🎯 Project Objectives

- Detect potholes in road images using object detection (YOLOv8).
- Demonstrate a full production-ready Data Science workflow.
- Provide an interactive web UI for real-time inference.
- Deliver clean, modular, well-documented code suitable for academic submission.

---

## 📊 Dataset

### Primary Recommended Dataset
**Pothole Detection** (MakeML / andrewmvd)  
- **Source**: [Kaggle – andrewmvd/pothole-detection](https://www.kaggle.com/datasets/andrewmvd/pothole-detection)  
- **Size**: 665 images, ~1,740 bounding boxes  
- **Format**: PASCAL VOC (XML annotations)  
- **Class**: Single class – `pothole`  
- **License**: Database Contents License (DbCL) v1.0

### Alternative Datasets
| Dataset | Size | Format | Link |
|---------|------|--------|------|
| Annotated Potholes with Severity | 717 images | Boxes + severity | [Kaggle](https://www.kaggle.com/datasets/idanbaru/annotated-potholes-with-severity-levels) |
| Road Damage (Potholes + Cracks + Manholes) | YOLO-ready | YOLO | [Kaggle](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes) |
| HRP4K (High-res) | 6,003 images | YOLO + COCO | [Zenodo](https://doi.org/10.5281/zenodo.17522874) |

### How to Obtain Data
1. Download the Kaggle dataset and place the contents into `data/raw/`.
2. Expected structure after download:
   ```
   data/raw/
   ├── images/          # or all .jpg files
   └── annotations/     # .xml files (PASCAL VOC)
   ```
3. Run the conversion scripts (see below).

---

## 🏗️ Project Structure

```
pothole-detection-system/
├── README.md
├── requirements.txt
├── data.yaml                 # YOLO dataset config
├── config/
│   └── default.yaml
├── scripts/
│   ├── 01_convert_voc_to_yolo.py
│   ├── 02_split_and_prepare.py
│   ├── 03_train.py
│   ├── 04_evaluate.py
│   ├── 05_predict.py
│   └── utils.py
├── app/
│   └── streamlit_app.py      # Interactive UI
├── notebooks/
│   └── full_pipeline.ipynb
├── models/                   # Trained weights go here
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── results/                  # Metrics, plots, predictions
└── utils/
```

---

## ⚙️ Installation

```bash
# Clone or copy the project
cd pothole-detection-system

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

**Note**: For GPU acceleration, install the appropriate PyTorch version from https://pytorch.org.

---

## 🚀 Quick Start (Step-by-Step)

### 1. Prepare Dataset
```bash
# Convert PASCAL VOC XML → YOLO format
python scripts/01_convert_voc_to_yolo.py \
    --images_dir data/raw/images \
    --annotations_dir data/raw/annotations \
    --output_dir data/processed

# Create train/val/test splits + data.yaml
python scripts/02_split_and_prepare.py \
    --processed_dir data/processed \
    --output_dir data/processed \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1
```

### 2. Train Model
```bash
python scripts/03_train.py \
    --data data.yaml \
    --model yolov8s.pt \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --project results \
    --name yolov8s_pothole
```

### 3. Evaluate
```bash
python scripts/04_evaluate.py \
    --weights results/yolov8s_pothole/weights/best.pt \
    --data data.yaml
```

### 4. Run Inference
```bash
# Single image
python scripts/05_predict.py \
    --weights results/yolov8s_pothole/weights/best.pt \
    --source path/to/image.jpg \
    --conf 0.25

# Folder of images
python scripts/05_predict.py \
    --weights results/yolov8s_pothole/weights/best.pt \
    --source path/to/folder/ \
    --save
```

### 5. Launch Interactive UI
```bash
streamlit run app/streamlit_app.py
```

---

## 📈 Expected Results (on 665-image dataset)

| Metric          | Typical Value (YOLOv8s, 50 epochs) |
|-----------------|------------------------------------|
| mAP@0.5         | 0.75 – 0.86                        |
| Precision       | 0.78 – 0.85                        |
| Recall          | 0.70 – 0.80                        |
| Inference Speed | ~30–50 FPS (GPU) / ~5–15 FPS (CPU) |

Results vary with augmentation, number of epochs, and exact split.

---

## 🖥️ Streamlit UI Features

- Upload single image or multiple images
- Adjust confidence & IoU thresholds live
- View detections with bounding boxes + confidence scores
- Display detection statistics
- Download annotated result image
- Option to run on webcam (if available)

---

## 🛠️ Technical Details

### Model
- **Primary**: Ultralytics YOLOv8 (nano / small / medium)
- Transfer learning from COCO pre-trained weights
- Automatic feature extraction via CNN backbone (CSPDarknet)

### Preprocessing & Augmentation
- Resize to 640×640
- Normalization
- Mosaic, mixup, HSV augmentation, horizontal flip, random brightness/contrast (handled by Ultralytics)

### Evaluation Metrics
- Precision, Recall, F1
- mAP@0.5 and mAP@0.5:0.95
- Confusion matrix
- Qualitative failure analysis

---

## 📝 Academic Deliverables Checklist

- [x] Complete modular codebase
- [x] Clear data pipeline (collection → processed YOLO format)
- [x] Model training script with logging
- [x] Quantitative evaluation + visualizations
- [x] Inference & prediction pipeline
- [x] Interactive visualization / UI (Streamlit)
- [x] Comprehensive README + documentation
- [ ] Trained weights + results (generated after training)
- [ ] Short demo video / screenshots of UI
- [ ] Report discussing methodology, results, limitations & future work

---

## 🔮 Future Extensions

- Multi-class detection (pothole + crack + manhole)
- Severity classification (minor / medium / major)
- Pothole size / depth estimation
- Real-time video streaming
- Edge deployment (ONNX / TensorRT / Raspberry Pi)
- GPS tagging + map visualization

---

## 📚 Citations

If you use the primary dataset:
```
@misc{makeml_potholes,
  title={Potholes Dataset},
  url={https://makeml.app/datasets/potholes},
  journal={Make ML}
}
```

For YOLOv8:
```
@software{ultralytics_yolov8,
  author = {Jocher, Glenn and others},
  title = {Ultralytics YOLOv8},
  url = {https://github.com/ultralytics/ultralytics},
  year = {2023}
}
```

---

## 👨‍💻 Author Notes

This project is designed as a complete, submission-ready LO6-level Data Science / Computer Vision project.  
All scripts are modular, well-commented, and follow best practices.

**Happy detecting!** 🕳️🚗
