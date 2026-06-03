import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import List, Dict, Any, Tuple, Optional

from age_model.datasets.processing import FaceAligner, RetinaFaceDetector
from age_model.age_groups import age_to_class

class UTKFaceDataset(Dataset):
    """
    Dataset loader for UTKFace.
    Parses ages from filenames: [age]_[gender]_[race]_[date&time].jpg
    Supports splitting into train, val, and test splits deterministically.
    """
    def __init__(self, 
                 root_dir: str, 
                 mode: str = "train", 
                 split_ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1), # train, val, test
                 is_preprocessed: bool = False,
                 image_size: int = 112,
                 align_on_the_fly: bool = False,
                 score_threshold: float = 0.5,
                 seed: int = 42):
        self.root_dir = root_dir
        self.mode = mode
        self.is_preprocessed = is_preprocessed
        self.image_size = image_size
        self.align_on_the_fly = align_on_the_fly
        self.seed = seed
        
        # Load and parse all images in the root directory
        all_samples = self._load_samples()
        
        # Split samples deterministically into train / val / test sets
        self.samples = self._split_samples(all_samples, split_ratios)
        
        # Set up face aligner and detector if on-the-fly alignment is requested
        if align_on_the_fly and not is_preprocessed:
            self.aligner = FaceAligner(crop_size=image_size)
            self.detector = RetinaFaceDetector(score_threshold=score_threshold)
        else:
            self.aligner = None
            self.detector = None

        # Build Augmentations using Albumentations
        self.transform = self._get_transforms()

    def _load_samples(self) -> List[Dict[str, Any]]:
        samples = []
        if not os.path.exists(self.root_dir):
            print(f"Warning: UTKFace directory {self.root_dir} not found.")
            return []

        # Find all files with typical image extensions
        extensions = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
        img_paths = []
        for ext in extensions:
            img_paths.extend(glob.glob(os.path.join(self.root_dir, ext)))
            img_paths.extend(glob.glob(os.path.join(self.root_dir, "**", ext), recursive=True))

        # Make unique and absolute
        img_paths = sorted(list(set(os.path.abspath(p) for p in img_paths)))
        print(f"Found {len(img_paths)} total images in {self.root_dir}. Parsing names...")

        for path in img_paths:
            basename = os.path.basename(path)
            # Standard UTKFace filename format: [age]_[gender]_[race]_[date&time].jpg
            parts = basename.split("_")
            if len(parts) < 3:
                # Invalid name format
                continue
                
            try:
                age = int(parts[0])
                gender = int(parts[1])
                race = int(parts[2])
            except ValueError:
                # Age or other field is not an integer
                continue

            # Validate range
            if age < 0 or age > 100:
                continue

            samples.append({
                "path": path,
                "age": age,
                "gender": gender,
                "race": race
            })

        print(f"Successfully parsed {len(samples)} valid UTKFace samples.")
        return samples

    def _split_samples(self, all_samples: List[Dict[str, Any]], split_ratios: Tuple[float, float, float]) -> List[Dict[str, Any]]:
        if not all_samples:
            return []

        # Set deterministic seed
        rng = np.random.default_rng(self.seed)
        
        # Shuffle samples indices
        num_samples = len(all_samples)
        indices = np.arange(num_samples)
        rng.shuffle(indices)

        # Compute split boundaries
        train_ratio, val_ratio, test_ratio = split_ratios
        total_ratio = train_ratio + val_ratio + test_ratio
        
        train_end = int((train_ratio / total_ratio) * num_samples)
        val_end = train_end + int((val_ratio / total_ratio) * num_samples)

        # Select indices based on mode
        if self.mode == "train":
            split_indices = indices[:train_end]
        elif self.mode in ["val", "validation"]:
            split_indices = indices[train_end:val_end]
        elif self.mode == "test":
            split_indices = indices[val_end:]
        else:
            raise ValueError(f"Unknown dataset mode: {self.mode}")

        split_samples = [all_samples[idx] for idx in split_indices]
        print(f"Split '{self.mode}': {len(split_samples)} samples (out of {num_samples} total).")
        return split_samples

    def _get_transforms(self) -> A.Compose:
        if self.mode == "train":
            # Augmentation policy:
            # HorizontalFlip, RandomBrightnessContrast, ColorJitter, CLAHE, GaussianBlur, RandomResizedCrop, Normalize
            return A.Compose([
                A.RandomResizedCrop(
                    size=(self.image_size, self.image_size), 
                    scale=(0.8, 1.0), 
                    ratio=(0.9, 1.1),
                    p=0.5
                ),
                A.Resize(height=self.image_size, width=self.image_size, p=1.0),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.3),
                A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            # Validation transform: Resize, Normalize
            return A.Compose([
                A.Resize(height=self.image_size, width=self.image_size, p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, float]:
        sample = self.samples[idx]
        img_path = sample["path"]
        target_age = sample["age"]

        # Read image
        img = cv2.imread(img_path)
        if img is None:
            # Fallback to a black image if there is a loading error
            img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Align on-the-fly if needed
        if self.align_on_the_fly and self.detector is not None and self.aligner is not None:
            aligned = self.detector.detect_and_align(img, self.aligner)
            if aligned is not None:
                img = aligned
            else:
                # If alignment fails, fall back to simple resize
                img = cv2.resize(img, (self.image_size, self.image_size))
        elif not self.is_preprocessed:
            # If not preprocessed and no alignment, just resize
            img = cv2.resize(img, (self.image_size, self.image_size))

        # Apply augmentations
        transformed = self.transform(image=img)
        img_tensor = transformed["image"]

        return img_tensor, age_to_class(int(target_age))
