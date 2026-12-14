# Data Directory

## Expected Structure after Download & Preparation

```
data/
├── raw/                          # Original downloaded dataset
│   ├── images/                   # .jpg / .png files
│   └── annotations/              # PASCAL VOC .xml files
│
└── processed/                    # After running conversion + split scripts
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

## How to Get the Dataset

### Option 1 – Kaggle (Recommended)
1. Go to: https://www.kaggle.com/datasets/andrewmvd/pothole-detection
2. Download and unzip.
3. Place the image files into `data/raw/images/`
4. Place the XML annotation files into `data/raw/annotations/`

Some versions of the dataset have a flat structure or different folder names.
Adjust the paths when calling the conversion script accordingly.

### Option 2 – Alternative Datasets
See the main README.md for other public datasets (severity-labeled, multi-class, high-resolution).

## Next Steps
```bash
python scripts/01_convert_voc_to_yolo.py \
    --images_dir data/raw/images \
    --annotations_dir data/raw/annotations \
    --output_dir data/processed

python scripts/02_split_and_prepare.py \
    --processed_dir data/processed \
    --output_dir data/processed
```
