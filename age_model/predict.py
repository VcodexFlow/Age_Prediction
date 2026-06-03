import os
import argparse
import yaml
import torch
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

from age_model.models.age_estimator import AgeEstimationModel
from age_model.datasets.processing import FaceAligner, RetinaFaceDetector
from age_model.age_groups import class_to_label, NUM_AGE_CLASSES


def parse_args():
    parser = argparse.ArgumentParser(description="Predict age group from a face image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input face image.")
    parser.add_argument("--config", type=str, default="age_model/configs/stage2_utkface.yaml",
                        help="Path to YAML configuration file.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage2_classification/best_model.pth",
                        help="Path to trained checkpoint file (.pth).")
    parser.add_argument("--output_crop", type=str, default="aligned_face_input.jpg",
                        help="Path to save the aligned face crop seen by the model.")
    return parser.parse_args()


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()

    # 1. Load config
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Configuration file {args.config} not found.")
    config = load_config(args.config)

    dataset_cfg = config["dataset"]
    model_cfg   = config["model"]
    train_cfg   = config["train"]

    image_size = dataset_cfg.get("image_size", 112)
    device = torch.device(train_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    # 2. Build model
    print(f"Building model ({model_cfg['backbone_name']})...")
    model = AgeEstimationModel(
        backbone_name=model_cfg["backbone_name"],
        pretrained=False,
        dropout_prob=model_cfg.get("dropout_prob", 0.5)
    )

    # 3. Load weights
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}\n"
            f"Train first with: python -m age_model.train --config age_model/configs/stage2_utkface.yaml"
        )

    print(f"Loading weights from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        clean_state_dict[name] = v

    model.load_state_dict(clean_state_dict, strict=True)
    model.to(device)
    model.eval()

    # 4. Load image
    if not os.path.exists(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    print(f"Reading image {args.image}...")
    # Use imdecode to handle Unicode paths
    img_bytes = np.fromfile(args.image, dtype=np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to decode image at {args.image}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 5. Detect and align face
    print("Detecting and aligning face...")
    detector = RetinaFaceDetector(score_threshold=0.5)
    aligner  = FaceAligner(crop_size=image_size)
    aligned_img = detector.detect_and_align(img_rgb, aligner)

    if aligned_img is not None:
        print("Success: Face detected and aligned.")
        img_input = aligned_img
        cv2.imwrite(args.output_crop, cv2.cvtColor(aligned_img, cv2.COLOR_RGB2BGR))
        print(f"Saved aligned face crop to {args.output_crop}")
    else:
        print("Warning: No face detected. Using resized image.")
        img_input = cv2.resize(img_rgb, (image_size, image_size))

    # 6. Normalize
    transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    tensor_input = transform(image=img_input)["image"].unsqueeze(0).to(device)

    # 7. Inference
    print("Running model prediction...")
    with torch.no_grad():
        logits = model(tensor_input)                        # (1, 8)
        probs  = torch.softmax(logits, dim=1)[0]            # (8,)
        pred_class = probs.argmax().item()
        confidence = probs[pred_class].item() * 100.0

    label = class_to_label(pred_class)

    print("\n" + "=" * 44)
    print("         AGE GROUP PREDICTION RESULT")
    print("=" * 44)
    print(f"  Input Image  : {args.image}")
    print(f"  Age Group    : {label}")
    print(f"  Confidence   : {confidence:.1f}%")
    print("=" * 44)
    print("\n  All class probabilities:")
    for i in range(NUM_AGE_CLASSES):
        bar = "#" * int(probs[i].item() * 30)
        print(f"  [{i}] {class_to_label(i):20s}  {probs[i].item()*100:5.1f}%  {bar}")
    print()


if __name__ == "__main__":
    main()
