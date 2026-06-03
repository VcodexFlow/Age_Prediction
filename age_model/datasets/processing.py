import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

class FaceAligner:
    """
    Performs similarity transform face alignment using 5 facial landmarks.
    Aligns facial landmarks to standard reference coordinates on a 112x112 grid.
    """
    def __init__(self, crop_size: int = 112):
        self.crop_size = crop_size
        
        # Standard reference facial landmarks for 112x112 crop
        # These are standard coordinates from InsightFace (ArcFace)
        self.ref_pts = np.array([
            [30.2946, 51.6963],  # Left eye
            [65.5318, 51.5014],  # Right eye
            [48.0252, 71.7366],  # Nose
            [33.5493, 92.3655],  # Left mouth corner
            [62.7299, 92.2041]   # Right mouth corner
        ], dtype=np.float32)
        
        # Scale reference points if crop_size is different from 112
        if crop_size != 112:
            scale = crop_size / 112.0
            self.ref_pts *= scale

    def align(self, image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        """
        Aligns the face in the image using the 5 keypoints.
        Args:
            image: RGB image of shape (H, W, 3) as a numpy array.
            landmarks: Numpy array of shape (5, 2) containing coordinates for:
                       [left_eye, right_eye, nose, left_mouth_corner, right_mouth_corner].
        Returns:
            Aligned and cropped face image of shape (crop_size, crop_size, 3).
        """
        # Estimate similarity transform matrix (rotation, scaling, translation)
        # Using LMEDS for robustness against noise
        M, inliers = cv2.estimateAffinePartial2D(landmarks, self.ref_pts, method=cv2.LMEDS)
        
        if M is None:
            # Fallback to standard affine transform using first 3 keypoints (eyes and nose)
            M = cv2.getAffineTransform(landmarks[:3], self.ref_pts[:3])
            
        warped = cv2.warpAffine(image, M, (self.crop_size, self.crop_size), borderValue=0)
        return warped


class RetinaFaceDetector:
    """
    Wrapper class for face detection and landmark estimation using RetinaFace.
    Supports both `tiny-retinaface` and `retina-face` packages.
    """
    def __init__(self, backend: str = "auto", score_threshold: float = 0.5):
        self.backend = backend
        self.score_threshold = score_threshold
        self.detector_fn = None
        self.detector_type = None
        self._initialize_detector()

    def _initialize_detector(self):
        # Attempt to import tiny-retinaface first (lightweight, PyTorch-native)
        if self.backend in ["auto", "tiny-retinaface"]:
            try:
                from retinaface import detect_faces
                self.detector_fn = detect_faces
                self.detector_type = "tiny-retinaface"
                return
            except ImportError:
                if self.backend == "tiny-retinaface":
                    raise ImportError("tiny-retinaface package is not installed.")

        # Attempt to import sefiks retina-face (TensorFlow-based)
        if self.backend in ["auto", "retina-face"]:
            try:
                from retinaface import RetinaFace
                self.detector_fn = RetinaFace.detect_faces
                self.detector_type = "retina-face"
                return
            except ImportError:
                if self.backend == "retina-face":
                    raise ImportError("retina-face package is not installed.")

        # Fallback if both packages fail to import in 'auto' mode
        if self.detector_fn is None:
            raise ImportError(
                "No RetinaFace backend could be imported. Please install tiny-retinaface or retina-face."
            )

    def detect_all(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detects all faces in an image and extracts bounding boxes, landmarks, and scores.
        Args:
            image: RGB image of shape (H, W, 3).
        Returns:
            List of dictionaries, each containing:
            - "box": [x1, y1, x2, y2] bounding box coordinates.
            - "landmarks": numpy array of shape (5, 2) facial keypoints.
            - "score": float confidence score.
        """
        results = []
        if self.detector_type == "tiny-retinaface":
            try:
                faces = self.detector_fn(image, score_threshold=self.score_threshold)
            except Exception:
                faces = self.detector_fn(image)
                
            if not faces:
                return []
            
            for face in faces:
                score = float(getattr(face, 'score', 0.0))
                if score < self.score_threshold:
                    continue
                
                # Extract box coordinates (x, y, w, h) -> (x1, y1, x2, y2)
                x1 = int(getattr(face, 'x', 0))
                y1 = int(getattr(face, 'y', 0))
                w = int(getattr(face, 'width', 0))
                h = int(getattr(face, 'height', 0))
                x2, y2 = x1 + w, y1 + h
                
                # Extract landmarks
                landmarks = []
                for pt in face.landmarks:
                    if hasattr(pt, 'x') and hasattr(pt, 'y'):
                        landmarks.append([pt.x, pt.y])
                    elif isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        landmarks.append([pt[0], pt[1]])
                    elif isinstance(pt, dict) and 'x' in pt and 'y' in pt:
                        landmarks.append([pt['x'], pt['y']])
                
                if len(landmarks) < 5:
                    continue
                
                landmarks_arr = np.array(landmarks[:5], dtype=np.float32)
                results.append({
                    "box": [x1, y1, x2, y2],
                    "landmarks": landmarks_arr,
                    "score": score
                })

        elif self.detector_type == "retina-face":
            bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            try:
                resp = self.detector_fn(bgr_image, threshold=self.score_threshold)
            except Exception:
                return []
            
            if not isinstance(resp, dict) or len(resp) == 0:
                return []
            
            for k, face in resp.items():
                score = float(face.get("score", 0.0))
                if score < self.score_threshold:
                    continue
                
                box = face.get("facial_area", [0, 0, 0, 0])
                landmarks_dict = face.get("landmarks", {})
                try:
                    landmarks_arr = np.array([
                        landmarks_dict["left_eye"],      # left eye
                        landmarks_dict["right_eye"],     # right eye
                        landmarks_dict["nose"],          # nose
                        landmarks_dict["mouth_left"],    # left mouth corner
                        landmarks_dict["mouth_right"]    # right mouth corner
                    ], dtype=np.float32)
                    results.append({
                        "box": box,
                        "landmarks": landmarks_arr,
                        "score": score
                    })
                except KeyError:
                    continue

        return results

    def detect_and_align(self, image: np.ndarray, aligner: FaceAligner) -> Optional[np.ndarray]:
        """
        Detects the most confident face in an image and aligns it.
        Args:
            image: RGB image of shape (H, W, 3).
            aligner: An instance of FaceAligner.
        Returns:
            Aligned face crop of shape (crop_size, crop_size, 3) or None if no face is detected.
        """
        faces = self.detect_all(image)
        if not faces:
            return None
        
        # Select best face (highest score)
        best_face = max(faces, key=lambda f: f["score"])
        return aligner.align(image, best_face["landmarks"])

        return None
