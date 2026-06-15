import cv2
import numpy as np
import mediapipe as mp

# -------------------------------
# Model paths
# -------------------------------

gender_model = r"D:\Age_Gender_Detection_AAM\age_net\gender_deploy.prototxt"
gender_weights = r"D:\Age_Gender_Detection_AAM\age_net\gender_net.caffemodel"

video_path = r"D:\Age_Gender_Detection_AAM\age_net\mall.mp4"
output_path = r"D:\Age_Gender_Detection_AAM\age_net\Final_Outputs\gender_detection_video_1_output.mp4"

# -------------------------------
# Labels
# -------------------------------

gender_labels = ['Male', 'Female']

# -------------------------------
# Load models
# -------------------------------

gender_net = cv2.dnn.readNetFromCaffe(gender_model, gender_weights)

print("✅ Gender model loaded")

# -------------------------------
# MediaPipe Face Detector
# -------------------------------

mp_face = mp.solutions.face_detection
face_detector = mp_face.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.4
)

# -------------------------------
# Video input
# -------------------------------

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error: Could not open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
writer = None

TARGET_WIDTH = 960

# -------------------------------
# Main loop
# -------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for speed
    h, w = frame.shape[:2]
    scale = TARGET_WIDTH / w
    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb)

    if results.detections:
        for det in results.detections:
            bbox = det.location_data.relative_bounding_box

            h, w, _ = frame.shape
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            pad = int(0.3 * bw)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            blob = cv2.dnn.blobFromImage(
                face, 1.0, (227, 227),
                (78.42, 87.76, 114.89)
            )

            # Gender
            gender_net.setInput(blob)
            gender = gender_labels[gender_net.forward()[0].argmax()]

            # Draw
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 0, 0), 2)
            cv2.putText(frame, gender,
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2)

    # -------------------------------
    # Initialize writer once
    # -------------------------------

    if writer is None:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (frame.shape[1], frame.shape[0])
        )

    writer.write(frame)

    cv2.imshow("Gender Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# Release resources
# -------------------------------

if writer is not None:
    writer.release()

cap.release()
cv2.destroyAllWindows()

print("✅ Output video saved successfully!")