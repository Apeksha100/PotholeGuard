#!/usr/bin/env python3
"""
03_train.py

Train a YOLOv8 model for pothole detection.

Usage:
    python scripts/03_train.py \
        --data data.yaml \
        --model yolov8s.pt \
        --epochs 50 \
        --imgsz 640 \
        --batch 16 \
        --project results \
        --name yolov8s_pothole
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def train(
    data: str,
    model: str = "yolov8s.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "results",
    name: str = "yolov8s_pothole",
    patience: int = 20,
    device: str = "",
    workers: int = 8,
    seed: int = 42
):
    """
    Train YOLOv8 model.
    """
    print("=" * 60)
    print("Pothole Detection – Model Training")
    print("=" * 60)
    print(f"Data config : {data}")
    print(f"Base model  : {model}")
    print(f"Epochs      : {epochs}")
    print(f"Image size  : {imgsz}")
    print(f"Batch size  : {batch}")
    print(f"Project     : {project}/{name}")
    print("=" * 60)

    # Load model (downloads pre-trained weights automatically if needed)
    yolo = YOLO(model)

    # Train
    results = yolo.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        patience=patience,
        device=device if device else None,  # auto-select
        workers=workers,
        seed=seed,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        # Augmentation is enabled by default in Ultralytics
        # You can override with: hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, degrees=10, etc.
    )

    print("\n[SUCCESS] Training finished!")
    print(f"Best weights saved to: {project}/{name}/weights/best.pt")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for pothole detection")
    parser.add_argument("--data", type=str, default="data.yaml",
                        help="Path to data.yaml")
    parser.add_argument("--model", type=str, default="yolov8s.pt",
                        help="Pretrained model (yolov8n.pt, yolov8s.pt, yolov8m.pt ...)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", type=str, default="results")
    parser.add_argument("--name", type=str, default="yolov8s_pothole")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early stopping patience")
    parser.add_argument("--device", type=str, default="",
                        help="cuda device, i.e. 0 or 0,1,2,3 or cpu")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(
        data=args.data,
        model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
