#!/usr/bin/env python3
"""
05_predict.py

Run inference with a trained pothole detection model on images, folders, or video.

Usage:
    # Single image
    python scripts/05_predict.py --weights best.pt --source image.jpg --conf 0.25

    # Folder
    python scripts/05_predict.py --weights best.pt --source path/to/folder/ --save

    # Video
    python scripts/05_predict.py --weights best.pt --source video.mp4 --save
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def predict(
    weights: str,
    source: str,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    save: bool = True,
    project: str = "results",
    name: str = "predict",
    show: bool = False,
    device: str = ""
):
    print("=" * 60)
    print("Pothole Detection – Inference")
    print("=" * 60)
    print(f"Weights : {weights}")
    print(f"Source  : {source}")
    print(f"Conf    : {conf}")
    print("=" * 60)

    model = YOLO(weights)

    results = model.predict(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=save,
        project=project,
        name=name,
        exist_ok=True,
        show=show,
        device=device if device else None,
        line_width=2,
        show_labels=True,
        show_conf=True
    )

    # Summary
    total_detections = 0
    for r in results:
        n = len(r.boxes) if r.boxes is not None else 0
        total_detections += n
        if hasattr(r, "path"):
            print(f"  {Path(r.path).name}: {n} pothole(s)")

    print(f"\n[SUCCESS] Total potholes detected: {total_detections}")
    if save:
        print(f"Annotated results saved to: {project}/{name}/")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run pothole detection inference")
    parser.add_argument("--weights", type=str, required=True,
                        help="Path to trained weights (best.pt)")
    parser.add_argument("--source", type=str, required=True,
                        help="Image, folder, or video path")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save", action="store_true", default=True,
                        help="Save annotated images/videos")
    parser.add_argument("--no-save", action="store_false", dest="save")
    parser.add_argument("--project", type=str, default="results")
    parser.add_argument("--name", type=str, default="predict")
    parser.add_argument("--show", action="store_true",
                        help="Display results (requires GUI)")
    parser.add_argument("--device", type=str, default="")
    args = parser.parse_args()

    predict(
        weights=args.weights,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        save=args.save,
        project=args.project,
        name=args.name,
        show=args.show,
        device=args.device
    )


if __name__ == "__main__":
    main()
