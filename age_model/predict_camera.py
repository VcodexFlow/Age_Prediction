import os
import time
import argparse
import yaml
import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

from age_model.models.age_estimator import AgeEstimationModel
from age_model.datasets.processing import FaceAligner, RetinaFaceDetector
from age_model.age_groups import class_to_label, NUM_AGE_CLASSES

def parse_args():
    parser = argparse.ArgumentParser(description="Real-time camera and video joint age and gender prediction demo.")
    parser.add_argument("--config", type=str, default="age_model/configs/stage2_utkface.yaml",
                        help="Path to YAML configuration file.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/stage2_classification/best_model.pth",
                        help="Path to trained checkpoint file (.pth).")
    parser.add_argument("--input", type=str, default="0",
                        help="Index of the camera device or path to a video file (default: '0').")
    parser.add_argument("--skip_frames", type=int, default=2,
                        help="Inference skip frame interval. Higher values increase UI frame rate (default: 2).")
    parser.add_argument("--score_threshold", type=float, default=0.5,
                        help="Confidence threshold for face detection (default: 0.5).")
    parser.add_argument("--width", type=int, default=None,
                        help="Requested frame width (optional).")
    parser.add_argument("--height", type=int, default=None,
                        help="Requested frame height (optional).")
    parser.add_argument("--gender_model", type=str, default="Gender_Detection/gender_deploy.prototxt",
                        help="Path to gender Caffe prototxt file.")
    parser.add_argument("--gender_weights", type=str, default="Gender_Detection/gender_net.caffemodel",
                        help="Path to gender Caffe weights file.")
    parser.add_argument("--disable_gender", action="store_true", help="Disable gender prediction.")
    parser.add_argument("--output_video", type=str, default=None,
                        help="Path to save the annotated output video file (optional).")
    parser.add_argument("--fps", type=float, default=None,
                        help="Manual override for the output video frame rate (FPS). If not specified, it is read automatically.")
    return parser.parse_args()


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def draw_tech_box(img, x1, y1, x2, y2, color, thickness=1, corner_length=15):
    """
    Draws a stylized sci-fi/high-tech bounding box around the face.
    """
    h, w, _ = img.shape
    # Ensure coordinates are within image boundaries
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    # Draw the main bounding box (thin)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    
    # Adjust corner length if box is too small
    box_w, box_h = x2 - x1, y2 - y1
    actual_corner_len = min(corner_length, box_w // 4, box_h // 4)
    if actual_corner_len <= 0:
        return

    # Draw thicker corners
    # Top-left
    cv2.line(img, (x1, y1), (x1 + actual_corner_len, y1), color, thickness + 2)
    cv2.line(img, (x1, y1), (x1, y1 + actual_corner_len), color, thickness + 2)
    # Top-right
    cv2.line(img, (x2, y1), (x2 - actual_corner_len, y1), color, thickness + 2)
    cv2.line(img, (x2, y1), (x2, y1 + actual_corner_len), color, thickness + 2)
    # Bottom-left
    cv2.line(img, (x1, y2), (x1 + actual_corner_len, y2), color, thickness + 2)
    cv2.line(img, (x1, y2), (x1, y2 - actual_corner_len), color, thickness + 2)
    # Bottom-right
    cv2.line(img, (x2, y2), (x2 - actual_corner_len, y2), color, thickness + 2)
    cv2.line(img, (x2, y2), (x2, y2 - actual_corner_len), color, thickness + 2)


def main():
    args = parse_args()

    # 1. Load config
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"Configuration file {args.config} not found.")
    config = load_config(args.config)

    dataset_cfg = config["dataset"]
    model_cfg = config["model"]
    train_cfg = config["train"]

    image_size = dataset_cfg.get("image_size", 112)
    device = torch.device(train_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    # 2. Build and Load Model
    print(f"Building model: {model_cfg['backbone_name']}...")
    model = AgeEstimationModel(
        backbone_name=model_cfg["backbone_name"],
        pretrained=False,
        dropout_prob=model_cfg.get("dropout_prob", 0.5)
    )

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Trained checkpoint {args.checkpoint} not found. Please train first.")

    print(f"Loading weights from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    # Clean prefixes
    clean_state_dict = {}
    for k, v in state_dict.items():
        name = k
        if name.startswith("module."):
            name = name[7:]
        clean_state_dict[name] = v

    model.load_state_dict(clean_state_dict, strict=True)
    model.to(device)
    model.eval()

    # 3. Initialize Face Detector & Aligner
    print(f"Initializing RetinaFace detector (score threshold: {args.score_threshold})...")
    detector = RetinaFaceDetector(score_threshold=args.score_threshold)
    aligner = FaceAligner(crop_size=image_size)

    # Albumentations normalization
    transform = A.Compose([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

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

    # 4. Setup Input Source Capture
    input_source = args.input
    if input_source.isdigit():
        input_source = int(input_source)
        is_camera = True
    else:
        is_camera = False

    print(f"Opening input source: {input_source}...")
    cap = None
    chosen_creator = None

    if is_camera:
        # Try different backends for camera
        backends = [
            ("Default", lambda: cv2.VideoCapture(input_source)),
            ("DirectShow (CAP_DSHOW)", lambda: cv2.VideoCapture(input_source + cv2.CAP_DSHOW)),
            ("MSMF (CAP_MSMF)", lambda: cv2.VideoCapture(input_source + cv2.CAP_MSMF))
        ]
        
        for name, creator in backends:
            try:
                print(f"Attempting connection via {name} backend...")
                temp_cap = creator()
                if temp_cap.isOpened():
                    # Test reading a frame
                    ret, frame = temp_cap.read()
                    if ret and frame is not None:
                        cap = temp_cap
                        chosen_creator = creator
                        print(f"Successfully connected using {name} backend!")
                        break
                    else:
                        temp_cap.release()
                else:
                    temp_cap.release()
            except Exception as e:
                print(f"Failed connecting via {name}: {e}")
    else:
        cap = cv2.VideoCapture(input_source)
        if cap.isOpened():
            print(f"Successfully opened video file: {input_source}")

    if cap is None or not cap.isOpened():
        print(f"\nError: Could not open input source {args.input}.")
        print("Please check:")
        print("1. If another application is using the camera.")
        print("2. If your video path is correct.")
        print("3. Try changing the input/camera index.")
        return

    # Set camera resolution (only if camera and requested)
    if is_camera and args.width is not None and args.height is not None:
        print(f"Attempting to set camera resolution to {args.width}x{args.height}...")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        
        ret, test_frame = cap.read()
        if not ret or test_frame is None:
            print("Warning: Setting custom resolution failed. Re-initializing default...")
            cap.release()
            cap = chosen_creator()

    # Setup Video Writer if requested
    writer = None
    if args.fps is not None:
        fps_out = args.fps
        print(f"Using manually specified frame rate: {fps_out} FPS")
    else:
        fps_out = cap.get(cv2.CAP_PROP_FPS)
        print(f"Automatically detected video frame rate: {fps_out} FPS")
        if fps_out <= 0 or np.isnan(fps_out):
            fps_out = 30.0
            print(f"Warning: Could not detect valid frame rate. Falling back to {fps_out} FPS")

    print("\n" + "=" * 50)
    print("            REAL-TIME JOINT DEMO RUNNING")
    print("=" * 50)
    print(" Press 'q' to Quit.")
    print(" Press 's' to Save a screen snapshot.")
    print("=" * 50 + "\n")

    frame_count = 0
    cached_faces = []
    fps_start_time = time.time()
    fps = 0.0

    # Clean theme colors (BGR format)
    neon_green = (128, 255, 0)
    neon_cyan = (255, 255, 0)
    white = (255, 255, 255)
    black = (0, 0, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            if not is_camera:
                print("End of video file reached or failed to read frame.")
            else:
                print("Error: Failed to grab frame.")
            break

        # Flip horizontally for natural mirror effect if camera
        if is_camera:
            frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Convert to RGB for detector and PyTorch model
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run inference if it's the target frame
        if frame_count % args.skip_frames == 0:
            detections = detector.detect_all(img_rgb)
            new_faces = []

            for det in detections:
                box = det["box"]
                landmarks = det["landmarks"]
                score = det["score"]

                # Extract and align the face for age prediction
                aligned_crop = aligner.align(img_rgb, landmarks)

                transformed = transform(image=aligned_crop)
                tensor_input = transformed["image"].unsqueeze(0).to(device)

                # Classify age group
                with torch.no_grad():
                    logits = model(tensor_input)
                    probs = torch.softmax(logits, dim=1)[0]
                    pred_class = probs.argmax().item()
                    confidence = probs[pred_class].item() * 100.0

                # Classify gender
                gender = None
                if gender_net is not None:
                    x1, y1, x2, y2 = box
                    bw = x2 - x1
                    bh = y2 - y1
                    pad = int(0.3 * bw)
                    x1_pad = max(0, x1 - pad)
                    y1_pad = max(0, y1 - pad)
                    x2_pad = min(w, x2 + pad)
                    y2_pad = min(h, y2 + pad)

                    face_crop = frame[y1_pad:y2_pad, x1_pad:x2_pad]
                    if face_crop.size > 0:
                        blob = cv2.dnn.blobFromImage(
                            face_crop, 1.0, (227, 227),
                            (78.42, 87.76, 114.89)
                        )
                        gender_net.setInput(blob)
                        gender = gender_labels[gender_net.forward()[0].argmax()]
                    else:
                        gender = "Unknown"

                new_faces.append({
                    "box": box,
                    "landmarks": landmarks,
                    "score": score,
                    "class": pred_class,
                    "confidence": confidence,
                    "gender": gender
                })

            cached_faces = new_faces

        # Calculate FPS
        frame_count += 1
        elapsed_time = time.time() - fps_start_time
        if elapsed_time >= 1.0:
            fps = frame_count / elapsed_time
            fps_start_time = time.time()
            frame_count = 0

        # Draw status scanner text if no faces are present
        if not cached_faces:
            status_text = "SCANNING FOR FACES..."
            cv2.putText(frame, status_text, (20, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
        else:
            status_text = f"ACTIVE TRACKING ({len(cached_faces)} FACE(S))"
            cv2.putText(frame, status_text, (20, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, neon_green, 2, cv2.LINE_AA)

        # Draw each face
        for face in cached_faces:
            box = face["box"]
            pred_class = face["class"]
            confidence = face["confidence"]
            landmarks = face["landmarks"]
            gender = face.get("gender")

            x1, y1, x2, y2 = box

            # Color by age group: green=young, yellow=middle, orange=mature, red=senior
            if pred_class <= 2:
                box_color = (0, 220, 80)
            elif pred_class <= 4:
                box_color = (0, 200, 255)
            elif pred_class <= 5:
                box_color = (0, 140, 255)
            else:
                box_color = (60, 60, 255)

            draw_tech_box(frame, x1, y1, x2, y2, box_color, thickness=1, corner_length=15)

            for pt in landmarks:
                cv2.circle(frame, (int(pt[0]), int(pt[1])), 3, neon_cyan, -1)

            lbl_parts = []
            if gender:
                lbl_parts.append(gender)
            lbl_parts.append(f"{class_to_label(pred_class)}")
            label = " | ".join(lbl_parts)

            (w_label, h_label), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            label_y = max(y1, h_label + 15)

            cv2.rectangle(frame, (x1, label_y - h_label - 12), (x1 + w_label + 10, label_y), box_color, cv2.FILLED)
            cv2.putText(frame, label, (x1 + 5, label_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, black, 2, cv2.LINE_AA)

        # Draw FPS indicator
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, white, 2, cv2.LINE_AA)

        # Write frame to video if output enabled
        if args.output_video is not None:
            if writer is None:
                # Ensure output directory exists
                out_dir = os.path.dirname(args.output_video)
                if out_dir:
                    os.makedirs(out_dir, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*'avc1')
                writer = cv2.VideoWriter(
                    args.output_video,
                    fourcc,
                    fps_out,
                    (frame.shape[1], frame.shape[0])
                )
            writer.write(frame)

        # Render current frame
        cv2.imshow("Age & Gender Estimation", frame)

        # Key listener
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Exiting real-time demo.")
            break
        elif key == ord('s'):
            screenshot_fn = f"camera_snapshot_{int(time.time())}.png"
            cv2.imwrite(screenshot_fn, frame)
            print(f"Saved snapshot to {screenshot_fn}")

    # Release resources
    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
