#!/usr/bin/env python3
"""Predict pothole presence with Random Forest (OpenCV 5 compatible features)."""

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np


def extract_features(img_bgr, size=(128, 128)):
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
            blocks.append(block.mean())
            blocks.append(block.std() if block.size else 0.0)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", default="results/random_forest/random_forest.pkl")
    args = parser.parse_args()

    with open(args.model, "rb") as f:
        clf = pickle.load(f)["model"]

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not read {args.image}")

    pred = clf.predict(extract_features(img).reshape(1, -1))[0]
    proba = clf.predict_proba(extract_features(img).reshape(1, -1))[0]
    print("Result :", "Pothole detected" if pred == 1 else "No pothole")
    print(f"Probabilities → no_pothole: {proba[0]:.3f} | pothole: {proba[1]:.3f}")


if __name__ == "__main__":
    main()
