"""
Real-time FSL alphabet recognition using webcam.

Features:
- Live webcam feed
- Hand detection using MediaPipe (optional)
- Letter prediction with confidence score
- Text buffer to form words/sentences
- Keyboard controls:
    S - Save current prediction to text buffer
    SPACE - Add space to text buffer
    D - Delete last character (backspace)
    C - Clear text buffer
    Q - Quit application

Two modes available:
1. Simple mode: Uses center ROI crop
2. MediaPipe mode: Detects hand first, then crops (more robust)
"""

import cv2
import numpy as np
import tensorflow as tf
import json
from pathlib import Path
import mediapipe as mp

# Configuration
MODEL_PATH = "fsl_letters_best.keras"
CLASS_NAMES_PATH = "class_names.json"
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.6
USE_MEDIAPIPE = True  # Set to False for simple center-crop mode

class FSLRecognizer:
    """Filipino Sign Language alphabet recognizer."""

    def __init__(self, model_path=MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
        """
        Initialize the FSL recognizer.

        Args:
            model_path: Path to trained model
            class_names_path: Path to class names JSON
        """
        # Load model
        print(f"Loading model from {model_path}...")
        self.model = tf.keras.models.load_model(model_path)
        print("✓ Model loaded")

        # Load class names
        if Path(class_names_path).exists():
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
        else:
            # Default A-Z if file not found
            self.class_names = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
            print("⚠ Class names file not found, using default A-Z")

        print(f"✓ Classes loaded: {len(self.class_names)} classes")

        # Initialize MediaPipe hands if enabled
        self.use_mediapipe = USE_MEDIAPIPE
        if self.use_mediapipe:
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_draw = mp.solutions.drawing_utils
            print("✓ MediaPipe hand detection enabled")
        else:
            print("✓ Simple center-crop mode enabled")

        # Text buffer
        self.text_buffer = ""
        self.last_prediction = None
        self.last_confidence = 0.0

    def preprocess_roi(self, roi):
        """
        Preprocess ROI for model prediction.

        Args:
            roi: Region of interest (BGR image)

        Returns:
            Preprocessed image array
        """
        if roi is None or roi.size == 0:
            return None

        # Resize to model input size
        roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))

        # Convert BGR to RGB
        roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_BGR2RGB)

        # Expand dimensions for batch
        roi_array = np.expand_dims(roi_rgb.astype('float32'), axis=0)

        return roi_array

    def predict(self, roi):
        """
        Predict sign language letter from ROI.

        Args:
            roi: Region of interest image

        Returns:
            pred_label: Predicted class label
            confidence: Prediction confidence
        """
        roi_array = self.preprocess_roi(roi)

        if roi_array is None:
            return None, 0.0

        # Predict
        preds = self.model.predict(roi_array, verbose=0)[0]
        pred_idx = np.argmax(preds)
        pred_label = self.class_names[pred_idx]
        confidence = float(preds[pred_idx])

        return pred_label, confidence

    def get_hand_roi_simple(self, frame):
        """
        Get ROI using simple center crop.

        Args:
            frame: Input frame

        Returns:
            roi: Cropped region
            bbox: Bounding box (x1, y1, x2, y2)
        """
        h, w, _ = frame.shape

        # Center crop
        box_size = 300
        x1 = w // 2 - box_size // 2
        y1 = h // 2 - box_size // 2
        x2 = x1 + box_size
        y2 = y1 + box_size

        # Ensure within bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        roi = frame[y1:y2, x1:x2]
        bbox = (x1, y1, x2, y2)

        return roi, bbox

    def get_hand_roi_mediapipe(self, frame):
        """
        Get ROI using MediaPipe hand detection.

        Args:
            frame: Input frame

        Returns:
            roi: Cropped hand region
            bbox: Bounding box (x1, y1, x2, y2)
            landmarks: Hand landmarks (optional)
        """
        h, w, _ = frame.shape

        # Convert to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect hands
        results = self.hands.process(frame_rgb)

        if results.multi_hand_landmarks:
            # Get first hand
            hand_landmarks = results.multi_hand_landmarks[0]

            # Calculate bounding box from landmarks
            x_coords = [lm.x for lm in hand_landmarks.landmark]
            y_coords = [lm.y for lm in hand_landmarks.landmark]

            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            # Add margin
            margin = 0.2
            width = x_max - x_min
            height = y_max - y_min
            x_min = max(0, x_min - margin * width)
            x_max = min(1, x_max + margin * width)
            y_min = max(0, y_min - margin * height)
            y_max = min(1, y_max + margin * height)

            # Convert to pixel coordinates
            x1 = int(x_min * w)
            y1 = int(y_min * h)
            x2 = int(x_max * w)
            y2 = int(y_max * h)

            roi = frame[y1:y2, x1:x2]
            bbox = (x1, y1, x2, y2)

            return roi, bbox, hand_landmarks
        else:
            # Fallback to center crop if no hand detected
            return self.get_hand_roi_simple(frame)[0], self.get_hand_roi_simple(frame)[1], None

    def draw_interface(self, frame, pred_label, confidence, bbox, hand_landmarks=None):
        """
        Draw user interface on frame.

        Args:
            frame: Input frame
            pred_label: Predicted label
            confidence: Prediction confidence
            bbox: Bounding box (x1, y1, x2, y2)
            hand_landmarks: MediaPipe hand landmarks (optional)
        """
        h, w, _ = frame.shape

        # Draw bounding box
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0) if confidence > CONFIDENCE_THRESHOLD else (255, 255, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw hand landmarks if available
        if hand_landmarks is not None:
            self.mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS
            )

        # Draw prediction box
        pred_text = f"Prediction: {pred_label} ({confidence:.2%})"
        cv2.rectangle(frame, (10, 10), (w - 10, 100), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (w - 10, 100), (255, 255, 255), 2)
        cv2.putText(frame, pred_text, (20, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

        # Draw text buffer
        text_display = f"Text: {self.text_buffer}"
        if len(self.text_buffer) > 50:
            text_display = f"Text: ...{self.text_buffer[-50:]}"

        cv2.rectangle(frame, (10, h - 100), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, h - 100), (w - 10, h - 10), (255, 255, 255), 2)
        cv2.putText(frame, text_display, (20, h - 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Draw instructions
        instructions = "S:Save | SPACE:Space | D:Delete | C:Clear | Q:Quit"
        cv2.putText(frame, instructions, (20, h - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return frame

    def run(self):
        """
        Run real-time recognition.
        """
        print("\n" + "="*60)
        print("FSL REAL-TIME RECOGNITION")
        print("="*60)
        print("\nControls:")
        print("  S       - Save current prediction to text")
        print("  SPACE   - Add space to text")
        print("  D       - Delete last character")
        print("  C       - Clear text buffer")
        print("  Q       - Quit")
        print("\n" + "="*60)

        # Open webcam
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("✗ Error: Could not open webcam")
            return

        print("\n✓ Webcam opened. Starting recognition...")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("✗ Error reading frame")
                break

            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # Get hand ROI
            if self.use_mediapipe:
                roi, bbox, hand_landmarks = self.get_hand_roi_mediapipe(frame)
            else:
                roi, bbox = self.get_hand_roi_simple(frame)
                hand_landmarks = None

            # Predict
            pred_label, confidence = self.predict(roi)

            if pred_label is not None:
                self.last_prediction = pred_label
                self.last_confidence = confidence

            # Draw interface
            frame = self.draw_interface(
                frame,
                self.last_prediction or "?",
                self.last_confidence,
                bbox,
                hand_landmarks
            )

            # Show frame
            cv2.imshow("FSL Letter Recognition", frame)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s') or key == ord('S'):
                # Save prediction
                if self.last_prediction and self.last_confidence > CONFIDENCE_THRESHOLD:
                    self.text_buffer += self.last_prediction
                    print(f"Saved: {self.last_prediction} → Text: {self.text_buffer}")
                else:
                    print(f"⚠ Low confidence ({self.last_confidence:.2%}), not saved")

            elif key == ord(' '):
                # Add space
                self.text_buffer += " "
                print(f"Added space → Text: {self.text_buffer}")

            elif key == ord('d') or key == ord('D'):
                # Delete last character
                if self.text_buffer:
                    deleted = self.text_buffer[-1]
                    self.text_buffer = self.text_buffer[:-1]
                    print(f"Deleted: '{deleted}' → Text: {self.text_buffer}")

            elif key == ord('c') or key == ord('C'):
                # Clear text
                self.text_buffer = ""
                print("Text buffer cleared")

            elif key == ord('q') or key == ord('Q'):
                # Quit
                break

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

        if self.use_mediapipe:
            self.hands.close()

        print("\n" + "="*60)
        print("FINAL TEXT:")
        print(f"  {self.text_buffer}")
        print("="*60)

if __name__ == "__main__":
    # Check if model exists
    if not Path(MODEL_PATH).exists():
        print(f"✗ Model not found at '{MODEL_PATH}'")
        print("Please run train_model.py first.")
        exit(1)

    # Create recognizer and run
    recognizer = FSLRecognizer()
    recognizer.run()
