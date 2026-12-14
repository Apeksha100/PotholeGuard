#!/usr/bin/env python3
"""
01_convert_voc_to_yolo.py

Convert PASCAL VOC XML annotations to YOLO format.
Also copies images into a clean processed directory structure.

Usage:
    python scripts/01_convert_voc_to_yolo.py \
        --images_dir data/raw/images \
        --annotations_dir data/raw/annotations \
        --output_dir data/processed \
        --class_name pothole
"""

import argparse
import shutil
from pathlib import Path
from tqdm import tqdm

# Allow running from project root
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from utils import ensure_dir, list_images, parse_voc_annotation, voc_to_yolo_bbox


def convert_dataset(
    images_dir: Path,
    annotations_dir: Path,
    output_dir: Path,
    class_name: str = "pothole",
    class_id: int = 0
):
    """
    Convert all VOC annotations to YOLO .txt files and copy images.
    """
    images_dir = Path(images_dir)
    annotations_dir = Path(annotations_dir)
    output_dir = Path(output_dir)

    images_out = ensure_dir(output_dir / "images")
    labels_out = ensure_dir(output_dir / "labels")

    # Collect all images
    image_paths = list_images(images_dir)
    if not image_paths:
        # Fallback: images might be mixed with annotations or in root
        image_paths = list_images(annotations_dir.parent)
        print(f"[INFO] No images found in {images_dir}, searching parent...")

    print(f"[INFO] Found {len(image_paths)} images")

    converted = 0
    skipped = 0
    empty_labels = 0

    for img_path in tqdm(image_paths, desc="Converting"):
        stem = img_path.stem
        xml_path = annotations_dir / f"{stem}.xml"

        # Also try alternative locations
        if not xml_path.exists():
            xml_path = images_dir / f"{stem}.xml"
        if not xml_path.exists():
            # Some datasets put everything flat
            xml_path = annotations_dir.parent / f"{stem}.xml"

        if not xml_path.exists():
            print(f"[WARN] No annotation for {img_path.name}, skipping")
            skipped += 1
            continue

        try:
            ann = parse_voc_annotation(xml_path)
        except Exception as e:
            print(f"[ERROR] Failed to parse {xml_path}: {e}")
            skipped += 1
            continue

        # Filter only the desired class (case-insensitive)
        yolo_lines = []
        for obj in ann["objects"]:
            name = obj["name"].lower()
            if name == class_name.lower() or name in ("pothole", "pot_hole", "hole"):
                xc, yc, w, h = voc_to_yolo_bbox(
                    obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"],
                    ann["width"], ann["height"]
                )
                yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        # Copy image
        dest_img = images_out / img_path.name
        if not dest_img.exists():
            shutil.copy2(img_path, dest_img)

        # Write label (even if empty – useful for negative samples)
        label_path = labels_out / f"{stem}.txt"
        with open(label_path, "w") as f:
            if yolo_lines:
                f.write("\n".join(yolo_lines) + "\n")
            else:
                empty_labels += 1

        converted += 1

    print(f"\n[SUCCESS] Converted {converted} images")
    print(f"          Skipped   : {skipped}")
    print(f"          Empty labels (no pothole): {empty_labels}")
    print(f"          Images → {images_out}")
    print(f"          Labels → {labels_out}")


def main():
    parser = argparse.ArgumentParser(description="Convert VOC to YOLO format")
    parser.add_argument("--images_dir", type=str, required=True,
                        help="Directory containing images")
    parser.add_argument("--annotations_dir", type=str, required=True,
                        help="Directory containing PASCAL VOC XML files")
    parser.add_argument("--output_dir", type=str, default="data/processed",
                        help="Output directory for images/ and labels/")
    parser.add_argument("--class_name", type=str, default="pothole",
                        help="Class name to keep (default: pothole)")
    args = parser.parse_args()

    convert_dataset(
        images_dir=Path(args.images_dir),
        annotations_dir=Path(args.annotations_dir),
        output_dir=Path(args.output_dir),
        class_name=args.class_name
    )


if __name__ == "__main__":
    main()
