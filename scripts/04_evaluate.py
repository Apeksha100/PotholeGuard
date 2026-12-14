#!/usr/bin/env python3
"""
04_evaluate.py

Evaluate a trained YOLOv8 model on the validation / test set.
Generates metrics, confusion matrix, and PR curves.

Usage:
    python scripts/04_evaluate.py \
        --weights results/yolov8s_pothole/weights/best.pt \
        --data data.yaml \
        --split test
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def evaluate(
    weights: str,
    data: str = "data.yaml",
    split: str = "test",
    imgsz: int = 640,
    conf: float = 0.001,
    iou: float = 0.6,
    project: str = "results",
    name: str = "eval"
):
    print("=" * 60)
    print("Pothole Detection – Model Evaluation")
    print("=" * 60)
    print(f"Weights : {weights}")
    print(f"Data    : {data}")
    print(f"Split   : {split}")
    print("=" * 60)

    model = YOLO(weights)

    # Run validation
    metrics = model.val(
        data=data,
        split=split,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        project=project,
        name=name,
        exist_ok=True,
        plots=True,          # save confusion matrix, PR curve, etc.
        save_json=True,      # COCO-style results
    )

    # Pretty print key metrics
    print("\n" + "=" * 40)
    print("EVALUATION RESULTS")
    print("=" * 40)

    try:
        # Ultralytics metrics object
        box = metrics.box
        print(f"mAP@0.5      : {box.map50:.4f}")
        print(f"mAP@0.5:0.95 : {box.map:.4f}")
        print(f"Precision    : {box.mp:.4f}")
        print(f"Recall       : {box.mr:.4f}")
    except Exception as e:
        print(f"[INFO] Could not extract detailed metrics automatically: {e}")
        print("Check the generated plots and results in the project folder.")

    print(f"\nPlots & detailed results saved under: {project}/{name}/")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 pothole model")
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to best.pt or last.pt")
    parser.add_argument("--data", type=str, default="data.yaml")
    parser.add_argument("--split", type=str, default="test",
                        choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--project", type=str, default="results")
    parser.add_argument("--name", type=str, default="eval")
    args = parser.parse_args()

    evaluate(
        weights=args.weights,
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        project=args.project,
        name=args.name
    )


if __name__ == "__main__":
    main()
