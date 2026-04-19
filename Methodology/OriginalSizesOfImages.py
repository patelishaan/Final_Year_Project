# ================================================================
# check_image_sizes.py  —  Check original image dimensions
# ================================================================

import os
import cv2
import pandas as pd
import numpy as np
from collections import Counter

# ================================================================
# PATHS
# ================================================================
APTOS_TRAIN_CSV = r"D:\APTOS2019\train_1.csv"
APTOS_TRAIN_DIR = r"D:\APTOS2019\train_images\train_images"

MESSIDOR_CSV    = r"D:\messidor 2 images\messidor_data.csv"
MESSIDOR_DIR    = r"D:\messidor 2 images\messidor-2\messidor-2\preprocess"

RESIZE_TARGET   = 380   # what we resize to


def analyse_sizes(name, csv_path, img_dir, has_extension=True, sample_limit=None):
    """
    Reads image sizes from a dataset and prints statistics.
    sample_limit: if set, only checks first N images (faster for large datasets)
    """
    df = pd.read_csv(csv_path)
    if sample_limit:
        df = df.head(sample_limit)

    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"  Total images in CSV : {len(pd.read_csv(csv_path)):,}")
    print(f"  Checking            : {len(df)} images")
    print(f"{'='*60}")

    widths, heights, sizes = [], [], []
    failed = 0

    for _, row in df.iterrows():
        id_code  = row["id_code"]
        filename = id_code if has_extension else id_code + ".png"
        img_path = os.path.join(img_dir, filename)

        img = cv2.imread(img_path)
        if img is None:
            failed += 1
            continue

        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
        sizes.append((w, h))

    if not widths:
        print("  No images could be read.")
        return

    # Most common sizes
    size_counter = Counter(sizes)
    print(f"\n  Failed to read      : {failed}")
    print(f"  Successfully read   : {len(widths)}")

    print(f"\n  Width  — min: {min(widths)}  max: {max(widths)}  "
          f"mean: {np.mean(widths):.0f}  median: {np.median(widths):.0f}")
    print(f"  Height — min: {min(heights)}  max: {max(heights)}  "
          f"mean: {np.mean(heights):.0f}  median: {np.median(heights):.0f}")

    print(f"\n  Most common sizes (W x H):")
    for size, count in size_counter.most_common(5):
        pct = count / len(widths) * 100
        print(f"    {size[0]:>5} x {size[1]:<5}  —  {count:>4} images  ({pct:.1f}%)")

    print(f"\n  Resized to          : {RESIZE_TARGET} x {RESIZE_TARGET}")
    avg_w = np.mean(widths)
    avg_h = np.mean(heights)
    scale_w = RESIZE_TARGET / avg_w
    scale_h = RESIZE_TARGET / avg_h
    print(f"  Average scale factor: {scale_w:.3f}x (width)  "
          f"{scale_h:.3f}x (height)")


# ================================================================
# RUN
# ================================================================
if __name__ == "__main__":

    # Check all APTOS train images
    analyse_sizes(
        name          = "APTOS 2019 — Train Images",
        csv_path      = APTOS_TRAIN_CSV,
        img_dir       = APTOS_TRAIN_DIR,
        has_extension = False,   # APTOS CSV has no extension
        sample_limit  = None     # check all — set to 100 for a quick sample
    )

    # Check all Messidor images
    analyse_sizes(
        name          = "Messidor-2 — Preprocessed Images",
        csv_path      = MESSIDOR_CSV,
        img_dir       = MESSIDOR_DIR,
        has_extension = True,    # Messidor CSV includes .png extension
        sample_limit  = None
    )

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"  Both datasets resized to {RESIZE_TARGET}x{RESIZE_TARGET} pixels")
    print(f"  Reason: EfficientNet-B4 native input resolution")
    print(f"{'='*60}\n")