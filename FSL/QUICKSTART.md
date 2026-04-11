# Quick Start Guide - FSL Recognition

Get up and running in 10 minutes!

## Prerequisites

- Python 3.8+
- Webcam
- Kaggle account

## Installation

```bash
# 1. Install dependencies
pip install tensorflow opencv-python mediapipe kagglehub scikit-learn matplotlib seaborn

# 2. Set up Kaggle credentials
# Download kaggle.json from https://www.kaggle.com/settings
# Place in ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json  # Linux/Mac only
```

## Training (5 Simple Steps)

```bash
# Step 1: Download dataset (~11,700 images, 26 classes)
python download_dataset.py

# Step 2: Prepare data (optional - good for verification)
python prepare_data.py

# Step 3: Train model (~15-30 minutes)
python train_model.py

# Step 4: Evaluate model
python evaluate_model.py

# Step 5: Test with webcam (LIVE!)
python realtime_inference.py
```

## Webcam Controls

- **S** - Save prediction to text
- **SPACE** - Add space
- **D** - Delete last character
- **C** - Clear all text
- **Q** - Quit

## Mobile Deployment

```bash
# Convert to TensorFlow Lite
python convert_to_tflite.py

# Use fsl_letters_quantized.tflite in Android/iOS app
# See android_integration_example.txt for details
```

## Expected Results

- Training accuracy: ~95-97%
- Validation accuracy: ~92-97%
- Real-time inference: ~30-50ms per frame
- Model size: ~2.5 MB (quantized)

## Troubleshooting

**Webcam won't open?**
```python
# Try different camera index (0, 1, 2...)
cap = cv2.VideoCapture(0)
```

**Low accuracy?**
- Check lighting (bright, even light)
- Use plain background
- Make clear hand gestures
- Ensure hand fills detection box

**Out of memory?**
```python
# Reduce batch size in train_model.py
BATCH_SIZE = 16  # or 8
```

## What's Next?

✅ Alphabet recognition (A-Z) - **Current**
🔄 Word recognition - Requires FSL-105 video dataset
🔄 Sentence translation - Future phase

See README.md for complete documentation.

---

**Have fun building! 🚀**
