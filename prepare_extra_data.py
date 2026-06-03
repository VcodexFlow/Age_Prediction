"""
prepare_extra_data.py
=====================
Converts the APPA-REAL dataset (archive 2) into UTKFace filename format:
    [age]_[gender]_[race]_[index].jpg

Dataset structure detected:
  C:\\Users\\LENOVO\\Downloads\\archive (2)\\
      labels.csv          ← file_name, real_age
      final_files\\
          final_files\\
              000000.jpg, 000001.jpg, ...

Output goes into a single folder you point stage2_utkface.yaml at.

Usage:
  python prepare_extra_data.py

Author: Antigravity
"""

import os
import csv
import shutil
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Where to write the renamed images
OUTPUT_DIR = r"d:\Azoca\Computer Vision Models\Age Prediction\data\appa_real_utkface"

# Path to the downloaded archive (2) folder
DATASET_ROOT = r"C:\Users\LENOVO\Downloads\archive (2)"

# CSV and images derived from root
LABELS_CSV   = os.path.join(DATASET_ROOT, "labels.csv")
IMAGES_DIR   = os.path.join(DATASET_ROOT, "final_files", "final_files")

# ─────────────────────────────────────────────────────────────────────────────

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_counter = 0
_skipped = 0


def copy_as_utkface(src_path: str, age: int, gender: int = 0, race: int = 4) -> bool:
    """Rename and copy image into UTKFace filename format."""
    global _counter, _skipped

    if not os.path.isfile(src_path):
        _skipped += 1
        return False

    ext = Path(src_path).suffix.lower()
    if ext not in VALID_EXTENSIONS:
        _skipped += 1
        return False

    if not (0 <= age <= 116):
        _skipped += 1
        return False

    # UTKFace format: [age]_[gender]_[race]_[index].jpg
    dst_name = f"{age}_{gender}_{race}_{_counter:09d}.jpg"
    dst_path = os.path.join(OUTPUT_DIR, dst_name)

    try:
        shutil.copy2(src_path, dst_path)
        _counter += 1
        return True
    except Exception as e:
        print(f"  [WARN] Could not copy {src_path}: {e}")
        _skipped += 1
        return False


def process_appa_real():
    """Process APPA-REAL dataset using labels.csv."""

    # Verify paths
    if not os.path.exists(LABELS_CSV):
        print(f"[ERROR] labels.csv not found at: {LABELS_CSV}")
        return
    if not os.path.exists(IMAGES_DIR):
        print(f"[ERROR] Images folder not found at: {IMAGES_DIR}")
        return

    print(f"\n-- APPA-REAL -----------------------------------------")
    print(f"  CSV     : {LABELS_CSV}")
    print(f"  Images  : {IMAGES_DIR}")
    print(f"  Output  : {OUTPUT_DIR}")
    print()

    with open(LABELS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"  Found {len(rows):,} rows in labels.csv")

    for row in rows:
        try:
            fname = row["file_name"].strip()
            age   = int(float(row["real_age"]))
        except (ValueError, KeyError, TypeError):
            global _skipped
            _skipped += 1
            continue

        img_path = os.path.join(IMAGES_DIR, fname)
        copy_as_utkface(img_path, age, gender=0, race=4)

        # Progress every 500 images
        if _counter % 500 == 0 and _counter > 0:
            print(f"  ... {_counter:,} copied", end="\r")

    print()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    process_appa_real()

    print("=" * 55)
    print(f"  [OK]  Images copied : {_counter:,}")
    print(f"  [--]  Skipped       : {_skipped:,}")
    print(f"  [>>]  Output folder : {OUTPUT_DIR}")
    print("=" * 55)
    print()
    print("Next steps:")
    print("  1. Open:  age_model/configs/stage2_utkface.yaml")
    print(f"  2. Set:   dataset.root_dir: \"{OUTPUT_DIR}\"")
    print("  3. Set:   model.pretrained_checkpoint: \"checkpoints/stage2_utkface/best_model.pth\"")
    print("  4. Set:   train.lr: 0.00002")
    print("  5. Run:   python -m age_model.train --config age_model/configs/stage2_utkface.yaml")
