# Real-Time Age Group Classification System

This repository contains a modular, high-performance PyTorch implementation of a **Real-Time Age Group Classification System**. 

The system maps detected faces into **8 distinct age categories** using a pretrained deep facial representation backbone combined with similarity transform face alignment, yielding high accuracy and robust generalization on live video streams.

---

## 🚀 Key Features
1. **8-Class Classification Head**: Categorizes faces into:
   * `Child` (0–12)
   * `Teen` (13–17)
   * `Young Adult` (18–25)
   * `Adult` (26–35)
   * `Middle Age` (36–45)
   * `Mature` (46–55)
   * `Senior` (56–65)
   * `Elderly` (66+)
2. **Robust Face Alignment**: Uses **RetinaFace** to detect 5 facial landmark keypoints (eyes, nose, mouth corners) and warp the face using **affine partial similarity transforms** to standard coordinate alignments on a $112 \times 112$ grid, resulting in pose-invariant classification.
3. **Advanced Architecture**: Combines a pretrained face verification backbone (**iResNet50 / ArcFace**) with a classification dense layer (`BatchNorm1d -> Dropout(0.5) -> Linear`).
4. **Optimized Training Loop**: Supports native Automatic Mixed Precision (AMP), gradient clipping, gradient accumulation, early stopping, and **Label Smoothing (0.1)** to reduce overconfidence and calibrate boundary classes.
5. **Real-Time Webcam Application**: Includes a live webcam demo featuring high-contrast, color-coded sci-fi bounding boxes rendering the predicted age bracket and confidence scores at high frame rates.

---

## 📊 Performance Metrics (UTKFace Test Set)

Evaluated on the unseen **UTKFace Test split (4,105 images)**:
* **Top-1 Accuracy (Exact Bracket Match)**: **`72.91%`**
* **Adjacent Accuracy ($\pm 1$ Class Range)**: **`95.86%`**

### Performance Breakdown by Age Bracket:

| Age Group | Sample Count | Top-1 Accuracy | Adjacent Accuracy |
| :--- | :---: | :---: | :---: |
| **Child (0-12)** | 747 | `96.79%` | `98.66%` |
| **Teen (13-17)** | 204 | `65.69%` | `92.16%` |
| **Young Adult (18-25)** | 578 | `62.28%` | `97.40%` |
| **Adult (26-35)** | 1123 | `76.49%` | `97.86%` |
| **Middle Age (36-45)** | 504 | `53.77%` | `96.63%` |
| **Mature (46-55)** | 368 | `60.87%` | `89.95%` |
| **Senior (56-65)** | 284 | `60.21%` | `88.73%` |
| **Elderly (66+)** | 297 | `84.51%` | `93.60%` |

---

## 📂 Project Structure

```
Age Prediction/
├── age_model/                     # Source package containing codebase modules
│   ├── age_groups.py              # Central definition for age categories (ranges & labels)
│   ├── train.py                   # Main entrypoint script to train classification head
│   ├── evaluate.py                # Main entrypoint script to run validation tests
│   ├── predict.py                 # CLI tool to run inference on a single static image file
│   ├── predict_camera.py          # Real-time webcam demo with HUD overlays
│   ├── preprocess.py              # Face crop alignment script for offline preprocessing
│   ├── test_pipeline.py           # Integration checks for shapes, loss, and scheduler
│   ├── configs/                   # Hyperparameter configurations
│   │   └── stage2_utkface.yaml    # Config parameters for UTKFace classification training
│   ├── datasets/                  # Custom dataset loader and face processing wrappers
│   │   ├── utkface.py             # UTKFace dataset class with Albumentations pipeline
│   │   └── processing.py          # RetinaFace and 5-point affine partial similarity transforms
│   ├── losses/                    # Loss functions
│   │   └── classification_loss.py # Cross-Entropy loss with Label Smoothing (0.1)
│   ├── models/                    # Model wrappers
│   │   ├── age_estimator.py       # AgeEstimationModel class (ArcFace + classification head)
│   │   └── backbones/             # Neural network backbones
│   │       └── iresnet.py         # iResNet50 model implementation (ArcFace)
│   └── training/                  # Custom loops & scheduling
│       ├── trainer.py             # Classification trainer (AMP, gradient steps, EarlyStopping)
│       └── scheduler.py           # Warmup + Cosine Annealing learning rate scheduler
├── prepare_extra_data.py          # Script to process & rename external datasets to UTKFace style
├── requirements.txt               # Project library dependencies
└── .gitignore                     # Git tracking exclusions (datasets, runs, weights)
```

---

## 🛠️ Setup Instructions

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Pre-trained Weights
Since the model weight files are too large for Git, the pre-trained weights are hosted as release assets:

1. **Age Estimation Weights (`best_model.pth`)**:
   * Download [best_model.pth](https://github.com/VcodexFlow/Age_Prediction/releases/download/v1.0.0/best_model.pth) from the **GitHub Releases** page.
   * Create the directory structure and place the file inside it:
     ```bash
     mkdir -p checkpoints/stage2_classification
     # Place best_model.pth inside checkpoints/stage2_classification/
     ```

2. **Gender Detection Weights (`gender_net.caffemodel`)**:
   * Download [gender_net.caffemodel](https://github.com/VcodexFlow/Age_Prediction/releases/download/v1.0.0/gender_net.caffemodel) from your **GitHub Releases** assets page (once uploaded).
   * Place the weights inside the `Gender_Detection/` directory next to `gender_deploy.prototxt`:
     ```bash
     # Place gender_net.caffemodel inside Gender_Detection/
     ```

### 3. Prepare datasets
Before training, place the dataset inside a directory (e.g. `data/utkface_aligned_cropped/`). You can optionally run the preprocessing script offline to pre-align and crop faces to accelerate training speeds up to 10x:
```bash
python age_model/preprocess.py --input_dir path/to/raw/images --output_dir data/utkface_aligned_cropped --image_size 112
```

### 4. Setup Config
Edit [age_model/configs/stage2_utkface.yaml](file:///d:/Azoca/Computer%20Vision%20Models/Age%20Prediction/age_model/configs/stage2_utkface.yaml) to point to your data directory:
```yaml
dataset:
  root_dir: "data/utkface_aligned_cropped"
  is_preprocessed: true
  align_on_the_fly: false
```

---

## 💻 How to Use

### Training the Model
Train the classification head on top of the iResNet50 ArcFace backbone:
```bash
python -m age_model.train --config age_model/configs/stage2_utkface.yaml
```

### Evaluating Performance
Calculate overall and per-group accuracies on the test split:
```bash
python -m age_model.evaluate --config age_model/configs/stage2_utkface.yaml --checkpoint checkpoints/stage2_classification/best_model.pth
```

### Single Image Inference
Predict both age group and gender for all detected faces in an image:
```bash
python -m age_model.predict --image path/to/photo.jpg --checkpoint checkpoints/stage2_classification/best_model.pth
```
* **Options**:
  - `--output_image`: Path to save the annotated output image with visual bounding boxes (default: `output_prediction.jpg`).
  - `--gender_model`: Path to Caffe prototxt file (default: `Gender_Detection/gender_deploy.prototxt`).
  - `--gender_weights`: Path to Caffe weights file (default: `Gender_Detection/gender_net.caffemodel`).
  - `--disable_gender`: Run only age prediction.

### Real-Time Camera & Video Stream
Run joint age and gender estimation on a live webcam feed or a video file:
```bash
# Using live webcam feed (camera index 0)
python -m age_model.predict_camera --input 0 --checkpoint checkpoints/stage2_classification/best_model.pth

# Using a video file
python -m age_model.predict_camera --input path/to/video.mp4 --checkpoint checkpoints/stage2_classification/best_model.pth
```
* **Options**:
  - `--output_video`: Optional path to record and save the processed stream (e.g. `output_video.mp4`).
  - `--disable_gender`: Run only age prediction.
* **Hotkeys**:
  - Press `s` to save a frame snapshot to your current folder.
  - Press `q` to close the viewer.
