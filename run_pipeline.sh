#!/bin/bash
# Quick pipeline runner for Pothole Detection System
# Usage: bash run_pipeline.sh

set -e

echo "=============================================="
echo "  Pothole Detection System – Full Pipeline"
echo "=============================================="

# Activate venv if present
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Check if data is prepared
if [ ! -d "data/processed/images/train" ]; then
    echo ""
    echo "[STEP 1] Dataset not prepared yet."
    echo "Please:"
    echo "  1. Download the Kaggle dataset into data/raw/"
    echo "  2. Run:"
    echo "       python scripts/01_convert_voc_to_yolo.py --images_dir data/raw/images --annotations_dir data/raw/annotations --output_dir data/processed"
    echo "       python scripts/02_split_and_prepare.py --processed_dir data/processed --output_dir data/processed"
    echo ""
    exit 1
fi

echo ""
echo "[STEP 2] Training YOLOv8s model..."
python scripts/03_train.py \
    --data data.yaml \
    --model yolov8s.pt \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --project results \
    --name yolov8s_pothole

echo ""
echo "[STEP 3] Evaluating on test set..."
python scripts/04_evaluate.py \
    --weights results/yolov8s_pothole/weights/best.pt \
    --data data.yaml \
    --split test

echo ""
echo "[STEP 4] Running inference on test images..."
python scripts/05_predict.py \
    --weights results/yolov8s_pothole/weights/best.pt \
    --source data/processed/images/test \
    --conf 0.25 \
    --save

echo ""
echo "=============================================="
echo "  Pipeline completed successfully!"
echo "  Launch UI with: streamlit run app/streamlit_app.py"
echo "=============================================="
