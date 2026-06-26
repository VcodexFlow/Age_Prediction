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
    parser = argparse.ArgumentParser(description="Predict age and gender from a face image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input face image.")
    parser.add_argument("--config", type=str, default="age_model/configs/stage2_utkface.yaml",
                        help="Path to YAML configuration file.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage2_classification/best_model.pth",
                        help="Path to trained checkpoint file (.pth).")
    parser.add_argument("--output_crop", type=str, default="aligned_face_input.png",
                        help="Path to save the last aligned face crop seen by the model.")
    parser.add_argument("--gender_model", type=str, default="Gender_Detection/gender_deploy.prototxt",
                        help="Path to gender Caffe prototxt file.")
    parser.add_argument("--gender_weights", type=str, default="Gender_Detection/gender_net.caffemodel",
                        help="Path to gender Caffe weights file.")
    parser.add_argument("--disable_gender", action="store_true", help="Disable gender prediction.")
    parser.add_argument("--output_image", type=str, default="output_prediction.png",
                        help="Path to save the annotated output image with bounding boxes.")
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
        try:
            from PIL import Image
            pil_img = Image.open(args.image).convert("RGB")
            img_rgb = np.array(pil_img)
            img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            print("Successfully decoded image using Pillow fallback.")
        except Exception as e:
            raise ValueError(f"Failed to decode image at {args.image} using OpenCV and Pillow: {e}")
    else:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Load gender model if enabled
    gender_net = None
    gender_labels = ['Male', 'Female']
    if not args.disable_gender:
        if os.path.exists(args.gender_model) and os.path.exists(args.gender_weights):
            print(f"Loading gender detection model from {args.gender_model}...")
            gender_net = cv2.dnn.readNetFromCaffe(args.gender_model, args.gender_weights)
            print("Gender model loaded successfully.")
        else:
            print("Warning: Gender model/weights files not found. Gender detection will be disabled.")

    # 5. Detect and align face
    print("Detecting faces...")
    detector = RetinaFaceDetector(score_threshold=0.5)
    aligner  = FaceAligner(crop_size=image_size)
    faces = detector.detect_all(img_rgb)

    transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    face_results = []
    img_annotated = img.copy()

    # Draw helper function (tech box style)
    def draw_tech_box(img_to_draw, x1, y1, x2, y2, color, thickness=2, corner_length=20):
        h, w, _ = img_to_draw.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        cv2.rectangle(img_to_draw, (x1, y1), (x2, y2), color, thickness)
        box_w, box_h = x2 - x1, y2 - y1
        actual_corner_len = min(corner_length, box_w // 4, box_h // 4)
        if actual_corner_len <= 0:
            return
        # Top-left
        cv2.line(img_to_draw, (x1, y1), (x1 + actual_corner_len, y1), color, thickness + 2)
        cv2.line(img_to_draw, (x1, y1), (x1, y1 + actual_corner_len), color, thickness + 2)
        # Top-right
        cv2.line(img_to_draw, (x2, y1), (x2 - actual_corner_len, y1), color, thickness + 2)
        cv2.line(img_to_draw, (x2, y1), (x2, y1 + actual_corner_len), color, thickness + 2)
        # Bottom-left
        cv2.line(img_to_draw, (x1, y2), (x1 + actual_corner_len, y2), color, thickness + 2)
        cv2.line(img_to_draw, (x1, y2), (x1, y2 - actual_corner_len), color, thickness + 2)
        # Bottom-right
        cv2.line(img_to_draw, (x2, y2), (x2 - actual_corner_len, y2), color, thickness + 2)
        cv2.line(img_to_draw, (x2, y2), (x2, y2 - actual_corner_len), color, thickness + 2)

    if len(faces) > 0:
        print(f"Success: {len(faces)} face(s) detected.")
        for idx, face_det in enumerate(faces):
            box = face_det["box"]
            landmarks = face_det["landmarks"]
            score = face_det["score"]

            aligned_img = aligner.align(img_rgb, landmarks)
            if idx == 0:
                cv2.imwrite(args.output_crop, cv2.cvtColor(aligned_img, cv2.COLOR_RGB2BGR))
                print(f"Saved primary aligned face crop to {args.output_crop}")

            tensor_input = transform(image=aligned_img)["image"].unsqueeze(0).to(device)

            # Inference (Age)
            with torch.no_grad():
                logits = model(tensor_input)
                probs  = torch.softmax(logits, dim=1)[0]
                pred_class = probs.argmax().item()
                age_confidence = probs[pred_class].item() * 100.0
            
            age_label = class_to_label(pred_class)

            # Inference (Gender)
            gender = None
            if gender_net is not None:
                x1, y1, x2, y2 = box
                bw = x2 - x1
                bh = y2 - y1
                pad = int(0.3 * bw)
                x1_pad = max(0, x1 - pad)
                y1_pad = max(0, y1 - pad)
                x2_pad = min(img.shape[1], x2 + pad)
                y2_pad = min(img.shape[0], y2 + pad)

                face_crop = img[y1_pad:y2_pad, x1_pad:x2_pad]
                if face_crop.size > 0:
                    blob = cv2.dnn.blobFromImage(
                        face_crop, 1.0, (227, 227),
                        (78.42, 87.76, 114.89)
                    )
                    gender_net.setInput(blob)
                    gender = gender_labels[gender_net.forward()[0].argmax()]
                else:
                    gender = "Unknown"

            face_results.append({
                "box": box,
                "landmarks": landmarks,
                "score": score,
                "age_class": pred_class,
                "age_label": age_label,
                "age_conf": age_confidence,
                "age_probs": probs,
                "gender": gender
            })

            # Draw overlays
            x1, y1, x2, y2 = box
            if pred_class <= 2:
                box_color = (0, 220, 80)
            elif pred_class <= 4:
                box_color = (0, 200, 255)
            elif pred_class <= 5:
                box_color = (0, 140, 255)
            else:
                box_color = (60, 60, 255)

            draw_tech_box(img_annotated, x1, y1, x2, y2, box_color, thickness=2, corner_length=15)

            for pt in landmarks:
                cv2.circle(img_annotated, (int(pt[0]), int(pt[1])), 3, (255, 255, 0), -1)

            lbl_parts = []
            if gender:
                lbl_parts.append(gender)
            lbl_parts.append(f"{age_label} {age_confidence:.0f}%")
            label_text = " | ".join(lbl_parts)

            (w_label, h_label), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(y1, h_label + 15)

            cv2.rectangle(img_annotated, (x1, label_y - h_label - 12), (x1 + w_label + 10, label_y), box_color, cv2.FILLED)
            cv2.putText(img_annotated, label_text, (x1 + 5, label_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

        cv2.imwrite(args.output_image, img_annotated)
        print(f"Saved annotated prediction image to {args.output_image}")

    else:
        print("Warning: No face detected. Using resized image for age prediction fallback.")
        img_input = cv2.resize(img_rgb, (image_size, image_size))
        tensor_input = transform(image=img_input)["image"].unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor_input)
            probs  = torch.softmax(logits, dim=1)[0]
            pred_class = probs.argmax().item()
            age_confidence = probs[pred_class].item() * 100.0

        age_label = class_to_label(pred_class)
        face_results.append({
            "box": [0, 0, img.shape[1], img.shape[0]],
            "landmarks": [],
            "score": 0.0,
            "age_class": pred_class,
            "age_label": age_label,
            "age_conf": age_confidence,
            "age_probs": probs,
            "gender": None
        })

    # Print results
    print("\n" + "=" * 44)
    print("      JOINT AGE & GENDER PREDICTION RESULT")
    print("=" * 44)
    print(f"  Input Image  : {args.image}")
    print(f"  Faces Found  : {len(faces)}")
    print("=" * 44)

    for idx, face in enumerate(face_results):
        print(f"\n  --- Face #{idx + 1} ---")
        if face["gender"]:
            print(f"  Gender       : {face['gender']}")
        print(f"  Age Group    : {face['age_label']}")
        print(f"  Confidence   : {face['age_conf']:.1f}%")
        print("\n  Class probabilities:")
        probs = face["age_probs"]
        for i in range(NUM_AGE_CLASSES):
            bar = "#" * int(probs[i].item() * 30)
            print(f"  [{i}] {class_to_label(i):20s}  {probs[i].item()*100:5.1f}%  {bar}")
    print()


if __name__ == "__main__":
    main()
