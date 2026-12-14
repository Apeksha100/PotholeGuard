#!/usr/bin/env python3
"""
02_split_and_prepare.py

Split processed images/labels into train / val / test sets
and generate a YOLO-compatible data.yaml file.

Usage:
    python scripts/02_split_and_prepare.py \
        --processed_dir data/processed \
        --output_dir data/processed \
        --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1
"""

import argparse
import random
import shutil
from pathlib import Path
from typing import List

import yaml
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from utils import ensure_dir, list_images, set_seed


def split_dataset(
    processed_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    set_seed(seed)
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir)

    images_dir = processed_dir / "images"
    labels_dir = processed_dir / "labels"

    image_paths = list_images(images_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    # Keep only images that have a corresponding label file
    valid_pairs = []
    for img in image_paths:
        label = labels_dir / f"{img.stem}.txt"
        if label.exists():
            valid_pairs.append((img, label))
        else:
            print(f"[WARN] Missing label for {img.name}")

    print(f"[INFO] Valid image-label pairs: {len(valid_pairs)}")

    random.shuffle(valid_pairs)

    n = len(valid_pairs)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    # remaining goes to test

    train_pairs = valid_pairs[:n_train]
    val_pairs = valid_pairs[n_train:n_train + n_val]
    test_pairs = valid_pairs[n_train + n_val:]

    splits = {
        "train": train_pairs,
        "val": val_pairs,
        "test": test_pairs
    }

    for split_name, pairs in splits.items():
        img_out = ensure_dir(output_dir / "images" / split_name)
        lbl_out = ensure_dir(output_dir / "labels" / split_name)

        # Clean previous files if any
        for f in img_out.glob("*"):
            f.unlink()
        for f in lbl_out.glob("*"):
            f.unlink()

        for img_path, lbl_path in tqdm(pairs, desc=f"Copying {split_name}"):
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / lbl_path.name)

        print(f"  {split_name:5s}: {len(pairs)} images")

    # Write data.yaml at project root (or output_dir parent)
    yaml_path = output_dir.parent.parent / "data.yaml"  # project root
    if not yaml_path.parent.exists():
        yaml_path = output_dir / "data.yaml"

    data_yaml = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["pothole"]
    }

    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, default_flow_style=False, sort_keys=False)

    print(f"\n[SUCCESS] data.yaml written to {yaml_path}")
    print(f"          Train: {len(train_pairs)} | Val: {len(val_pairs)} | Test: {len(test_pairs)}")


def main():
    parser = argparse.ArgumentParser(description="Split dataset and create data.yaml")
    parser.add_argument("--processed_dir", type=str, default="data/processed",
                        help="Directory containing images/ and labels/ (flat)")
    parser.add_argument("--output_dir", type=str, default="data/processed",
                        help="Where to create images/{train,val,test} structure")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_dataset(
        processed_dir=Path(args.processed_dir),
        output_dir=Path(args.output_dir),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
