"""
Configuration file for FSL Recognition System.

Modify these settings to customize the system behavior.
All Python scripts will use these configurations.
"""

from pathlib import Path

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

# Dataset directory
DATA_DIR = Path("dataset")

# Kaggle dataset identifier
KAGGLE_DATASET = "japorton/fsl-dataset"

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

# Image input size (height, width)
# MobileNetV2 expects 224x224, don't change unless using different base model
IMG_SIZE = (224, 224)

# Base model architecture
# Options: "MobileNetV2", "MobileNetV3Small", "MobileNetV3Large", "EfficientNetB0"
BASE_MODEL = "MobileNetV2"

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Training hyperparameters
BATCH_SIZE = 32              # Reduce if out of memory (try 16 or 8)
EPOCHS = 20                  # Maximum number of training epochs
LEARNING_RATE = 0.001        # Initial learning rate
SEED = 42                    # Random seed for reproducibility

# Train/validation split
VALIDATION_SPLIT = 0.2       # 20% of data for validation

# Data augmentation settings
AUGMENTATION = {
    "horizontal_flip": True,
    "rotation": 0.1,         # Max rotation: ±10%
    "zoom": 0.15,            # Max zoom: ±15%
    "translation": 0.1,      # Max translation: ±10%
}

# Early stopping
EARLY_STOPPING_PATIENCE = 5  # Stop if no improvement for N epochs
REDUCE_LR_PATIENCE = 3       # Reduce learning rate if no improvement for N epochs
MIN_LEARNING_RATE = 1e-7     # Minimum learning rate

# Model regularization
DROPOUT_RATE = 0.3           # Dropout rate in classification head

# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================

# Number of top/bottom classes to display in analysis
TOP_K_CLASSES = 5

# Confusion matrix settings
CM_FIGSIZE = (14, 12)        # Figure size for confusion matrix plot
CM_COLORMAP = "Blues"        # Color scheme: "Blues", "Greens", "Reds", etc.

# ============================================================================
# REAL-TIME INFERENCE CONFIGURATION
# ============================================================================

# Camera settings
CAMERA_INDEX = 0             # Webcam index (0 for default, try 1, 2 if doesn't work)
CAMERA_WIDTH = 640           # Camera resolution width
CAMERA_HEIGHT = 480          # Camera resolution height

# Hand detection
USE_MEDIAPIPE = True         # Use MediaPipe for hand detection (vs simple center crop)
MAX_NUM_HANDS = 1            # Maximum hands to detect (1 or 2)

# MediaPipe confidence thresholds
MP_DETECTION_CONFIDENCE = 0.5   # Minimum confidence for hand detection
MP_TRACKING_CONFIDENCE = 0.5    # Minimum confidence for hand tracking

# ROI (Region of Interest) settings
ROI_BOX_SIZE = 300           # Size of hand detection box (pixels)
ROI_MARGIN = 0.2             # Margin around detected hand (% of hand size)

# Prediction settings
CONFIDENCE_THRESHOLD = 0.6   # Minimum confidence to save prediction
MIN_CONSECUTIVE_FRAMES = 1   # Minimum frames with same prediction before accepting

# Display settings
DISPLAY_FPS = True           # Show FPS counter
FONT_SCALE = 1.0             # Text size multiplier
FONT_THICKNESS = 2           # Text thickness

# ============================================================================
# MOBILE DEPLOYMENT CONFIGURATION
# ============================================================================

# TensorFlow Lite conversion
TFLITE_QUANTIZE = True       # Apply quantization for smaller model size

# Optimization options
TFLITE_OPTIMIZATION = [
    "DEFAULT",               # Dynamic range quantization
    # "OPTIMIZE_FOR_SIZE",   # Aggressive size optimization
    # "OPTIMIZE_FOR_LATENCY" # Latency optimization
]

# ============================================================================
# FILE PATHS
# ============================================================================

# Model files
MODEL_BEST = "fsl_letters_best.keras"
MODEL_FINAL = "fsl_letters_final.keras"
TFLITE_MODEL = "fsl_letters.tflite"
TFLITE_MODEL_QUANTIZED = "fsl_letters_quantized.tflite"

# Metadata files
CLASS_NAMES_FILE = "class_names.json"
TRAINING_METADATA_FILE = "training_metadata.json"
MODEL_METADATA_FILE = "model_metadata.json"

# Output files
TRAINING_HISTORY_PLOT = "training_history.png"
CONFUSION_MATRIX_PLOT = "confusion_matrix.png"
PER_CLASS_ACCURACY_PLOT = "per_class_accuracy.png"
DATASET_SAMPLES_PLOT = "dataset_samples.png"
CLASSIFICATION_REPORT_FILE = "classification_report.json"
EVALUATION_SUMMARY_FILE = "evaluation_summary.json"

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

# Logging level
# Options: "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
LOG_LEVEL = "INFO"

# Save training logs
SAVE_TRAINING_LOG = True
TRAINING_LOG_FILE = "training.log"

# TensorFlow logging
# 0 = all messages, 1 = filter out INFO, 2 = filter out WARNING, 3 = filter out ERROR
TF_CPP_MIN_LOG_LEVEL = "2"

# ============================================================================
# PERFORMANCE CONFIGURATION
# ============================================================================

# Multi-threading
NUM_WORKERS = 4              # Number of worker threads for data loading
USE_MULTIPROCESSING = False  # Use multiprocessing instead of threading

# GPU settings
USE_GPU = True               # Use GPU if available
GPU_MEMORY_GROWTH = True     # Allow dynamic GPU memory allocation

# Mixed precision training (faster on modern GPUs)
USE_MIXED_PRECISION = False  # Enable mixed precision (float16/float32)

# ============================================================================
# ADVANCED CONFIGURATION
# ============================================================================

# Class weights (for imbalanced datasets)
USE_CLASS_WEIGHTS = False    # Auto-compute class weights

# Transfer learning settings
FREEZE_BASE_MODEL = True     # Freeze base model layers initially
UNFREEZE_LAYERS = 0          # Number of top layers to unfreeze (0 = all frozen)

# Fine-tuning (Phase 2 of training)
ENABLE_FINE_TUNING = False   # Enable fine-tuning after initial training
FINE_TUNE_EPOCHS = 10        # Additional epochs for fine-tuning
FINE_TUNE_LEARNING_RATE = 1e-5  # Lower learning rate for fine-tuning

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_model_config():
    """Get model configuration as dictionary."""
    return {
        "img_size": IMG_SIZE,
        "base_model": BASE_MODEL,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "dropout_rate": DROPOUT_RATE,
    }

def get_training_config():
    """Get training configuration as dictionary."""
    return {
        "epochs": EPOCHS,
        "validation_split": VALIDATION_SPLIT,
        "augmentation": AUGMENTATION,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    }

def print_config():
    """Print current configuration."""
    print("=" * 60)
    print("FSL RECOGNITION SYSTEM - CONFIGURATION")
    print("=" * 60)
    print(f"\nDataset: {DATA_DIR}")
    print(f"Image size: {IMG_SIZE}")
    print(f"Base model: {BASE_MODEL}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Use MediaPipe: {USE_MEDIAPIPE}")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print(f"TFLite quantization: {TFLITE_QUANTIZE}")
    print("=" * 60)

# ============================================================================
# GPU SETUP (Auto-executed when config is imported)
# ============================================================================

if USE_GPU:
    try:
        import tensorflow as tf

        # Set GPU memory growth
        if GPU_MEMORY_GROWTH:
            gpus = tf.config.list_physical_devices('GPU')
            if gpus:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print(f"✓ GPU memory growth enabled for {len(gpus)} GPU(s)")

        # Enable mixed precision
        if USE_MIXED_PRECISION:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
            print("✓ Mixed precision training enabled")

    except Exception as e:
        print(f"⚠ GPU setup warning: {e}")

# ============================================================================

if __name__ == "__main__":
    # Print configuration when run directly
    print_config()
