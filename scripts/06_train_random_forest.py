#!/usr/bin/env python3
"""
06_train_random_forest.py

Random Forest: pothole vs no-pothole.
Builds negative samples by cropping road regions that do NOT overlap GT boxes.

Usage:
    python scripts/06_train_random_forest.py --data_dir data/processed --out_dir results/random_forest
"""

import argparse
import json
import pickle
import random
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def list_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])


def read_yolo_boxes(label_path: Path, img_w: int, img_h: int):
    """Return list of (x1,y1,x2,y2) pixel boxes from YOLO txt."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, xc, yc, bw, bh = map(float, parts[:5])
        x1 = int((xc - bw / 2) * img_w)
        y1 = int((yc - bh / 2) * img_h)
        x2 = int((xc + bw / 2) * img_w)
        y2 = int((yc + bh / 2) * img_h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes


def extract_features(img_bgr: np.ndarray, size=(128, 128)) -> np.ndarray:
    img = cv2.resize(img_bgr, size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist_feats = []
    for i in range(3):
        h = cv2.calcHist([hsv], [i], None, [16], [0, 256])
        hist_feats.append(cv2.normalize(h, h).flatten())
    color_feat = np.concatenate(hist_feats)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    blocks = []
    for y in range(0, size[1], 16):
        for x in range(0, size[0], 16):
            block = mag[y : y + 16, x : x + 16]
            blocks.append(float(block.mean()))
            blocks.append(float(block.std()) if block.size else 0.0)
    edge_feat = np.array(blocks, dtype=np.float32)
    stats = np.array(
        [
            gray.mean(), gray.std(),
            float(np.percentile(gray, 25)), float(np.percentile(gray, 75)),
            img[:, :, 0].mean(), img[:, :, 1].mean(), img[:, :, 2].mean(),
            mag.mean(), mag.std(),
        ],
        dtype=np.float32,
    )
    return np.concatenate([edge_feat, color_feat, stats]).astype(np.float32)


def overlaps(a, b, iou_thresh=0.05):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return False
    area_a = (ax2 - ax1) * (ay2 - ay1)
    return inter / max(area_a, 1) > iou_thresh


def sample_negative_crop(img, gt_boxes, crop=128, tries=40):
    h, w = img.shape[:2]
    if h < crop or w < crop:
        return None
    for _ in range(tries):
        x1 = random.randint(0, w - crop)
        y1 = random.randint(0, h - crop)
        x2, y2 = x1 + crop, y1 + crop
        cand = (x1, y1, x2, y2)
        if any(overlaps(cand, b) for b in gt_boxes):
            continue
        return img[y1:y2, x1:x2]
    return None


def load_dataset(data_dir: Path, neg_per_image: int = 2, seed: int = 42):
    random.seed(seed)
    X, y = [], []

    for split in ("train", "val", "test"):
        img_dir = data_dir / "images" / split
        lbl_dir = data_dir / "labels" / split
        if not img_dir.exists():
            continue
        images = list_images(img_dir)
        for img_path in tqdm(images, desc=f"Samples {split}"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            boxes = read_yolo_boxes(lbl_dir / f"{img_path.stem}.txt", w, h)

            # Positive: crop around each pothole (or full image if no box parse)
            if boxes:
                for (x1, y1, x2, y2) in boxes:
                    pad = 8
                    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
                    crop = img[cy1:cy2, cx1:cx2]
                    if crop.size == 0:
                        continue
                    X.append(extract_features(crop))
                    y.append(1)
            else:
                X.append(extract_features(img))
                y.append(0)

            # Negatives: random road patches with no overlap
            for _ in range(neg_per_image):
                neg = sample_negative_crop(img, boxes)
                if neg is not None:
                    X.append(extract_features(neg))
                    y.append(0)

    return np.array(X), np.array(y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--out_dir", default="results/random_forest")
    parser.add_argument("--n_estimators", type=int, default=200)
    parser.add_argument("--max_depth", type=int, default=20)
    parser.add_argument("--neg_per_image", type=int, default=2)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("Random Forest – Pothole vs Road (with negatives)")
    print("=" * 50)

    X, y = load_dataset(Path(args.data_dir), neg_per_image=args.neg_per_image, seed=args.seed)
    if len(X) == 0:
        raise SystemExit("No samples found")

    print(f"Samples: {len(X)} | Pothole: {int(y.sum())} | No-pothole: {int((y == 0).sum())}")
    print(f"Feature dim: {X.shape[1]}")

    if len(np.unique(y)) < 2:
        raise SystemExit(
            "Still only one class. Check labels exist under data/processed/labels/"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.seed,
        n_jobs=-1,
        class_weight="balanced",
    )
    print("Training...")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("\n--- Test Results ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1       : {f1:.4f}")
    print(
        classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["no_pothole", "pothole"], zero_division=0
        )
    )
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("Confusion matrix [rows=true 0/1, cols=pred 0/1]:")
    print(cm)

    with open(out_dir / "random_forest.pkl", "wb") as f:
        pickle.dump({"model": clf, "feature_size": X.shape[1]}, f)

    (out_dir / "metrics.txt").write_text(
        f"accuracy={acc:.4f}\nprecision={prec:.4f}\nrecall={rec:.4f}\nf1={f1:.4f}\n"
        f"n_train={len(y_train)}\nn_test={len(y_test)}\n"
        f"n_pos={int(y.sum())}\nn_neg={int((y==0).sum())}\n"
    )

    imp = clf.feature_importances_
    n_stats, n_color = 9, 48
    n_edge = max(0, len(imp) - n_color - n_stats)
    g_edge = float(imp[:n_edge].sum())
    g_color = float(imp[n_edge : n_edge + n_color].sum())
    g_stats = float(imp[n_edge + n_color :].sum())
    total = g_edge + g_color + g_stats + 1e-9
    fi = {
        "available": True,
        "groups": [
            {"name": "Shape / edges (gradients)", "importance": round(g_edge / total, 4)},
            {"name": "Color distribution", "importance": round(g_color / total, 4)},
            {"name": "Brightness / contrast stats", "importance": round(g_stats / total, 4)},
        ],
        "note": "Computed from trained Random Forest on this dataset.",
    }
    (out_dir / "feature_importance.json").write_text(json.dumps(fi, indent=2))
    print(f"\nSaved → {out_dir / 'random_forest.pkl'}")
    print(f"Saved → {out_dir / 'feature_importance.json'}")


if __name__ == "__main__":
    main()
