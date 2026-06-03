import os
import argparse
import cv2
import glob
from tqdm import tqdm
import numpy as np
from typing import Optional

from age_model.datasets.processing import FaceAligner, RetinaFaceDetector

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess and align human faces in images.")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to raw image directory.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save aligned face crops.")
    parser.add_argument("--image_size", type=int, default=112, help="Resolution of output face crops.")
    parser.add_argument("--score_threshold", type=float, default=0.5, help="RetinaFace detection threshold.")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "tiny-retinaface", "retina-face"],
                        help="Face detection backend package to use.")
    return parser.parse_args()


def preprocess_dataset(input_dir: str, 
                       output_dir: str, 
                       image_size: int, 
                       score_threshold: float, 
                       backend: str) -> None:
    """
    Iterates over all images in input_dir, aligns faces using RetinaFace,
    and saves aligned crops to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize detector and aligner
    print(f"Initializing face detector ('{backend}') and aligner (size: {image_size})...")
    try:
        detector = RetinaFaceDetector(backend=backend, score_threshold=score_threshold)
        aligner = FaceAligner(crop_size=image_size)
    except Exception as e:
        print(f"Error initializing detector: {e}")
        print("Please ensure that either 'tiny-retinaface' or 'retina-face' is installed.")
        return

    # Find all images
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    img_paths = []
    for ext in extensions:
        img_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        img_paths.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))

    img_paths = sorted(list(set(os.path.abspath(p) for p in img_paths)))
    total_images = len(img_paths)
    
    if total_images == 0:
        print(f"No images found in {input_dir}. Exiting.")
        return

    print(f"Found {total_images} images to process. Aligning faces...")
    
    success_count = 0
    fail_count = 0
    
    # Process images with progress bar
    for path in tqdm(img_paths, desc="Preprocessing"):
        # Determine relative path to maintain directory structure if nested
        rel_path = os.path.relpath(path, input_dir)
        save_path = os.path.join(output_dir, rel_path)
        
        # Ensure target subdirectories exist
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Read image
        img = cv2.imread(path)
        if img is None:
            fail_count += 1
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect and align face
        try:
            aligned_face = detector.detect_and_align(img_rgb, aligner)
        except Exception as e:
            aligned_face = None
            
        if aligned_face is not None:
            # Save aligned crop
            # Convert back to BGR for saving
            aligned_face_bgr = cv2.cvtColor(aligned_face, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, aligned_face_bgr)
            success_count += 1
        else:
            # Face detection or alignment failed
            fail_count += 1
            
    print("\n" + "=" * 40)
    print("        PREPROCESSING STATISTICS")
    print("=" * 40)
    print(f"Total processed:      {total_images}")
    print(f"Successfully aligned: {success_count} ({success_count / total_images * 100:.2f}%)")
    print(f"Failed (no face):     {fail_count} ({fail_count / total_images * 100:.2f}%)")
    print("=" * 40)


if __name__ == "__main__":
    args = parse_args()
    preprocess_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        score_threshold=args.score_threshold,
        backend=args.backend
    )
