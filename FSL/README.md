# Filipino Sign Language (FSL) Alphabet Recognition System

A complete machine learning system for recognizing Filipino Sign Language alphabet gestures (A-Z) with real-time camera inference and mobile deployment support.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Step-by-Step Usage](#step-by-step-usage)
- [Mobile Deployment](#mobile-deployment)
- [System Architecture](#system-architecture)
- [Limitations & Future Work](#limitations--future-work)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)

## 🎯 Overview

This system uses deep learning to recognize static Filipino Sign Language alphabet gestures (A-Z). It's built with:

- **TensorFlow/Keras** for model training
- **MobileNetV2** transfer learning for efficiency
- **OpenCV** for camera input
- **MediaPipe** for hand detection (optional)
- **TensorFlow Lite** for mobile deployment

The system is designed in phases:
- **Phase 1 (Current)**: Alphabet recognition (A-Z) ✅
- **Phase 2 (Future)**: Dynamic word recognition using video sequences
- **Phase 3 (Future)**: Full sentence translation with symbols

## ✨ Features

- ✅ Real-time alphabet recognition from webcam
- ✅ 26-letter FSL alphabet classification
- ✅ Transfer learning with MobileNetV2 (optimized for mobile)
- ✅ Data augmentation for robust training
- ✅ Comprehensive evaluation metrics
- ✅ TensorFlow Lite conversion for mobile deployment
- ✅ Text buffer to form words/sentences
- ✅ MediaPipe hand detection support
- ✅ Android integration guide

## 📁 Project Structure

```
fsl-recognition/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
│
├── download_dataset.py                 # Step 1: Download FSL dataset from Kaggle
├── prepare_data.py                     # Step 2: Prepare and analyze dataset
├── train_model.py                      # Step 3: Train the model
├── evaluate_model.py                   # Step 4: Evaluate model performance
├── realtime_inference.py               # Step 5: Real-time webcam recognition
├── convert_to_tflite.py                # Step 6: Convert to mobile model
│
├── android_integration_example.txt     # Android integration guide
│
├── dataset/                            # FSL alphabet dataset (created after download)
│   ├── A/
│   ├── B/
│   └── ...
│
└── Generated files:
    ├── fsl_letters_best.keras          # Best model (highest validation accuracy)
    ├── fsl_letters_final.keras         # Final model (after all epochs)
    ├── fsl_letters.tflite              # TensorFlow Lite model (standard)
    ├── fsl_letters_quantized.tflite    # TensorFlow Lite model (optimized)
    ├── class_names.json                # Class label names
    ├── training_metadata.json          # Training statistics
    ├── training_history.png            # Accuracy/loss plots
    ├── confusion_matrix.png            # Confusion matrix heatmap
    ├── per_class_accuracy.png          # Per-class accuracy chart
    ├── classification_report.json      # Detailed metrics
    ├── evaluation_summary.json         # Evaluation summary
    └── model_metadata.json             # Mobile deployment metadata
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- Webcam (for real-time testing)
- Kaggle API credentials (for dataset download)

### Step 1: Clone or Download This Project

```bash
cd fsl-recognition
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install tensorflow opencv-python mediapipe kagglehub scikit-learn matplotlib seaborn numpy
```

### Step 3: Set Up Kaggle API Credentials

1. Create a Kaggle account at https://www.kaggle.com
2. Go to Account Settings → API → Create New API Token
3. Download `kaggle.json`
4. Place it in `~/.kaggle/kaggle.json` (Linux/Mac) or `C:\Users\<username>\.kaggle\kaggle.json` (Windows)
5. Set permissions (Linux/Mac only):

```bash
chmod 600 ~/.kaggle/kaggle.json
```

## 📖 Step-by-Step Usage

### Step 1: Download Dataset

```bash
python download_dataset.py
```

**What it does:**
- Downloads FSL alphabet dataset from Kaggle (11,700 images, 26 classes)
- Creates `dataset/` folder with subfolders for each letter (A-Z)
- Each letter has ~450 sample images

**Expected output:**
```
✓ Dataset downloaded successfully!
Path to dataset files: /path/to/downloaded/dataset
✓ Dataset copied to './dataset' for easier access
Found 26 classes: ['A', 'B', 'C', 'D', 'E']...['X', 'Y', 'Z']
```

---

### Step 2: Prepare and Analyze Dataset

```bash
python prepare_data.py
```

**What it does:**
- Loads dataset using TensorFlow's image loading utilities
- Splits into training (80%) and validation (20%) sets
- Analyzes class distribution and balance
- Generates sample visualization (`dataset_samples.png`)

**Expected output:**
```
✓ Dataset loaded: 26 classes
Training images: ~9360
Validation images: ~2340
✓ Dataset is balanced
✓ Sample visualization saved to 'dataset_samples.png'
```

**Check the output:**
- Open `dataset_samples.png` to see example images from the dataset

---

### Step 3: Train the Model

```bash
python train_model.py
```

**What it does:**
- Creates MobileNetV2-based model with transfer learning
- Applies data augmentation (rotation, flip, zoom, translation)
- Trains for up to 20 epochs with early stopping
- Saves best model based on validation accuracy
- Generates training history plots

**Expected output:**
```
✓ Model created
Total params: 2,481,050
Trainable params: 236,826

Starting training for 20 epochs...
Epoch 1/20: loss: 2.8156 - accuracy: 0.2145 - val_loss: 1.9234 - val_accuracy: 0.4521
Epoch 2/20: loss: 1.5234 - accuracy: 0.5678 - val_loss: 0.8765 - val_accuracy: 0.7234
...
Best validation accuracy: 0.9645

✓ Best model saved to 'fsl_letters_best.keras'
✓ Training history saved to 'training_history.png'
```

**What to expect:**
- Training takes 10-30 minutes depending on your hardware
- Validation accuracy should reach 90%+ (typically 94-97%)
- GPU accelerates training significantly (but not required)

**Check the output:**
- Open `training_history.png` to see accuracy/loss curves
- Review `training_metadata.json` for detailed stats

---

### Step 4: Evaluate the Model

```bash
python evaluate_model.py
```

**What it does:**
- Loads best model and validation dataset
- Generates comprehensive evaluation metrics
- Creates confusion matrix and per-class accuracy plots
- Identifies best and worst performing classes
- Finds common classification errors

**Expected output:**
```
OVERALL ACCURACY: 0.9524 (95.24%)

CLASSIFICATION REPORT
              precision    recall  f1-score   support

           A     0.9680    0.9787    0.9733       94
           B     0.9362    0.9574    0.9467       94
         ...

Top 5 best performing classes:
  1. A: 97.87%
  2. C: 96.81%
  ...

Top 5 classes needing improvement:
  1. M: 89.36%
  2. N: 90.43%
  ...
```

**Generated files:**
- `confusion_matrix.png` - Heatmap showing prediction patterns
- `per_class_accuracy.png` - Bar chart of accuracy per letter
- `classification_report.json` - Detailed metrics in JSON
- `evaluation_summary.json` - Summary statistics

**Analysis tips:**
- Letters with similar hand shapes may confuse the model (e.g., M vs N)
- Very high accuracy (>99%) might indicate overfitting
- Target: 92-97% validation accuracy is excellent

---

### Step 5: Real-Time Webcam Recognition

```bash
python realtime_inference.py
```

**What it does:**
- Opens webcam and displays live video
- Detects hand using MediaPipe (or uses center crop)
- Classifies FSL alphabet gesture in real-time
- Shows prediction and confidence score
- Allows building text from recognized letters

**Controls:**
- **S** - Save current prediction to text buffer
- **SPACE** - Add space to text
- **D** - Delete last character (backspace)
- **C** - Clear entire text buffer
- **Q** - Quit application

**Expected output:**
```
✓ Model loaded
✓ MediaPipe hand detection enabled
✓ Webcam opened. Starting recognition...

[Live camera window appears]
Prediction: B (0.94)
Text: HELLO
```

**Tips for best results:**
1. **Lighting**: Use good, even lighting
2. **Background**: Use plain background (reduces noise)
3. **Hand position**: Keep hand centered in the detection box
4. **Hand clarity**: Make clear, distinct gestures
5. **Distance**: Keep hand at consistent distance from camera
6. **Confidence threshold**: Only save predictions with confidence > 60%

**Troubleshooting:**
- If webcam doesn't open: Check camera permissions and connections
- Low accuracy: Ensure good lighting and clear hand gestures
- No hand detected: Move hand into center of frame, try different distance

---

### Step 6: Convert to Mobile Model

```bash
python convert_to_tflite.py
```

**What it does:**
- Converts Keras model to TensorFlow Lite format
- Creates both standard and quantized versions
- Quantized model is ~4x smaller with minimal accuracy loss
- Tests both models to verify conversion
- Compares outputs to ensure accuracy preservation
- Generates metadata for mobile deployment

**Expected output:**
```
✓ Model saved to 'fsl_letters.tflite'
  File size: 9.12 MB

✓ Model saved to 'fsl_letters_quantized.tflite'
  File size: 2.38 MB

✓ Comparison complete (10 random images)
  Average difference: 0.000342
  ✓ Models are nearly identical (excellent conversion)

Quantized model is 73.9% smaller
Use quantized model for mobile deployment
```

**Generated files:**
- `fsl_letters.tflite` - Standard TFLite model (~9 MB)
- `fsl_letters_quantized.tflite` - Optimized model (~2.5 MB) ⭐ **Use this for mobile**
- `model_metadata.json` - Deployment information

**Which model to use:**
- **Mobile apps**: Use quantized version (smaller, faster, almost same accuracy)
- **High-accuracy needs**: Use standard version if quantization reduces accuracy too much
- In practice, quantized model performs nearly identically to standard version

---

## 📱 Mobile Deployment

### Android Integration

The system includes a complete Android integration guide.

**See:** `android_integration_example.txt`

**Quick steps:**

1. **Add TensorFlow Lite dependency** to `build.gradle`:
   ```gradle
   implementation 'org.tensorflow:tensorflow-lite:2.14.0'
   ```

2. **Copy model** to `app/src/main/assets/`:
   - `fsl_letters_quantized.tflite`
   - `labels.txt` (A-Z, one per line)

3. **Add camera permission** to `AndroidManifest.xml`:
   ```xml
   <uses-permission android:name="android.permission.CAMERA" />
   ```

4. **Implement classifier** (see `android_integration_example.txt` for complete code)

5. **Build and test** on Android device

**Performance:**
- Inference time: ~30-50ms per frame on modern Android devices
- Works on Android 7.0+ (API level 24+)
- GPU acceleration available via TFLite GPU delegate

### iOS Integration

Similar process using TensorFlow Lite Swift:

1. Add TensorFlowLiteSwift to your Xcode project
2. Use the same `.tflite` model file
3. Implement camera input using AVFoundation
4. Run inference on captured frames

---

## 🏗️ System Architecture

### Training Pipeline

```
Kaggle Dataset (11,700 images, 26 classes)
    ↓
Data Loading & Augmentation
    ↓
MobileNetV2 Base Model (pretrained on ImageNet)
    ↓
Custom Classification Head (Dense + Dropout)
    ↓
Training with Early Stopping
    ↓
Saved Keras Model (.keras)
```

### Real-Time Inference Pipeline

```
Webcam Frame
    ↓
MediaPipe Hand Detection (optional)
    ↓
Hand Region Cropping
    ↓
Resize to 224×224
    ↓
Model Prediction
    ↓
Confidence Filtering
    ↓
Display Result + Text Buffer
```

### Mobile Deployment Pipeline

```
Keras Model (.keras)
    ↓
TensorFlow Lite Conversion
    ↓
Quantization (float32 → int8)
    ↓
TFLite Model (.tflite, ~2.5MB)
    ↓
Android/iOS App Integration
    ↓
On-Device Real-Time Inference
```

## ⚠️ Limitations & Future Work

### Current Capabilities ✅

- Recognize FSL alphabet letters (A-Z)
- Real-time recognition from webcam
- Mobile deployment ready
- Text buffer to form words

### Current Limitations ⚠️

**Dataset Limitation:**
The Kaggle FSL dataset contains **only static alphabet images (A-Z)**, not dynamic word signs or symbols.

This means:
- ✅ Can recognize individual letters
- ❌ Cannot recognize complete FSL words (which often use different signs)
- ❌ Cannot recognize dynamic gestures (motion-based signs)
- ❌ Cannot recognize symbols (punctuation, numbers) unless added to dataset

**To build full word/sentence recognition:**
1. Add a **video dataset** like FSL-105 (105 Filipino Sign Language word signs)
2. Extract hand landmarks per frame using MediaPipe
3. Build sequence model (LSTM, BiLSTM, or Transformer)
4. Train on temporal features (sequences of hand positions)

### Future Enhancements (Phase 2 & 3)

**Phase 2 - Dynamic Word Recognition:**
- [ ] Integrate FSL-105 or similar video dataset
- [ ] Extract MediaPipe hand landmarks (21 keypoints per hand)
- [ ] Build LSTM/BiLSTM sequence classifier
- [ ] Train on temporal gesture patterns
- [ ] Recognize 100+ common FSL words

**Phase 3 - Full System:**
- [ ] Add symbols (numbers, punctuation)
- [ ] Implement sentence builder with grammar rules
- [ ] Add text-to-speech output
- [ ] Multi-hand support (two-handed signs)
- [ ] Confidence-based error correction
- [ ] User feedback and continuous learning

**Other Improvements:**
- [ ] Real-time frame smoothing (reduce jitter)
- [ ] Debouncing repeated predictions
- [ ] User calibration mode
- [ ] Offline speech synthesis
- [ ] Multi-language support
- [ ] Cloud training pipeline
- [ ] Model versioning and A/B testing

---

## 🔧 Technical Details

### Model Architecture

```
Input: 224×224×3 RGB image

Layer 1: Data Augmentation
  - Random horizontal flip
  - Random rotation (±10°)
  - Random zoom (±15%)
  - Random translation (±10%)

Layer 2: MobileNetV2 (pretrained, frozen)
  - Efficient depth-wise separable convolutions
  - 53 layers, 3.4M parameters
  - ImageNet pretrained weights

Layer 3: Classification Head
  - Global Average Pooling
  - Dropout (30%)
  - Dense(26, activation='softmax')

Output: 26-class probability distribution (A-Z)
```

**Why MobileNetV2?**
- Designed for mobile/edge devices
- Small model size (~14MB before quantization)
- Fast inference (~30-50ms on mobile)
- Excellent accuracy despite compact size

### Training Configuration

- **Optimizer**: Adam (lr=0.001)
- **Loss**: Sparse Categorical Crossentropy
- **Batch Size**: 32
- **Epochs**: 20 (with early stopping)
- **Train/Val Split**: 80/20
- **Early Stopping**: Patience=5 epochs
- **Learning Rate Reduction**: Factor=0.5, Patience=3

### Data Augmentation

Augmentation prevents overfitting and improves generalization:

- **Horizontal flip**: Mirror images (50% probability)
- **Rotation**: ±10° random rotation
- **Zoom**: ±15% random scale
- **Translation**: ±10% shift in x/y

### Evaluation Metrics

- **Accuracy**: Overall correct predictions / total predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Shows which classes are confused with each other

---

## 🐛 Troubleshooting

### Installation Issues

**Problem**: `pip install` fails for TensorFlow

**Solution**:
```bash
# Try installing with specific version
pip install tensorflow==2.15.0

# Or use conda
conda install tensorflow
```

---

**Problem**: Kaggle API credentials error

**Solution**:
1. Download `kaggle.json` from Kaggle account settings
2. Place in correct location:
   - Linux/Mac: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
3. Set permissions (Linux/Mac): `chmod 600 ~/.kaggle/kaggle.json`

---

### Training Issues

**Problem**: Out of memory during training

**Solution**:
```python
# In train_model.py, reduce batch size
BATCH_SIZE = 16  # or even 8
```

---

**Problem**: Very low validation accuracy (<70%)

**Possible causes**:
- Dataset not downloaded correctly
- Data corruption
- Insufficient training epochs

**Solution**:
1. Re-download dataset
2. Increase epochs to 30
3. Check `dataset_samples.png` to verify data quality

---

### Real-Time Inference Issues

**Problem**: Webcam doesn't open

**Solution**:
```python
# Try different camera index in realtime_inference.py
cap = cv2.VideoCapture(0)  # Try 0, 1, 2, etc.
```

On Linux, check permissions:
```bash
sudo usermod -a -G video $USER
# Then log out and log back in
```

---

**Problem**: Hand not detected (MediaPipe mode)

**Solution**:
1. Ensure good lighting
2. Use plain background
3. Keep hand clearly visible
4. Try simple mode: Set `USE_MEDIAPIPE = False` in `realtime_inference.py`

---

**Problem**: Low prediction accuracy in real-time

**Possible causes**:
- Poor lighting
- Different hand orientation than training data
- Background noise

**Solutions**:
1. Improve lighting conditions
2. Use plain background
3. Make clearer, more distinct gestures
4. Collect and retrain with your own images
5. Adjust confidence threshold

---

### Mobile Deployment Issues

**Problem**: Model too large for mobile app

**Solution**:
- Use quantized model (`fsl_letters_quantized.tflite`)
- Apply further compression if needed
- Consider using even smaller base model (MobileNetV3-Small)

---

**Problem**: Slow inference on mobile

**Solution**:
```kotlin
// Enable GPU acceleration in Android
import org.tensorflow.lite.gpu.GpuDelegate

val options = Interpreter.Options()
options.addDelegate(GpuDelegate())
val interpreter = Interpreter(model, options)
```

---

## 📞 Support & Resources

### Documentation
- TensorFlow Lite: https://www.tensorflow.org/lite
- MediaPipe: https://developers.google.com/mediapipe
- MobileNetV2 Paper: https://arxiv.org/abs/1801.04381

### Datasets
- Current: FSL-Dataset (Kaggle) - Alphabet only
- For words: FSL-105 - 105 Filipino Sign Language video signs
- For custom: Record your own dataset

### Citation

If you use this system in academic work, please cite:

```
@misc{fsl-alphabet-recognition,
  title={Filipino Sign Language Alphabet Recognition System},
  author={Your Name},
  year={2026},
  publisher={GitHub},
  url={https://github.com/yourusername/fsl-recognition}
}
```

---

## 🎓 Educational Context

This system is designed for:
- **Computer vision learning**: Hands-on experience with CNNs, transfer learning
- **Mobile ML deployment**: Real-world TensorFlow Lite integration
- **Accessibility technology**: Building assistive tools for deaf/hard-of-hearing community
- **Sign language research**: Foundation for FSL recognition research

**Important Note for Students/Researchers:**
This is a **starter system for alphabet recognition**. To build a complete FSL translator for real-world use, you must extend it with dynamic gesture recognition (Phase 2) using video datasets and sequence models.

---

## 📄 License

MIT License - Feel free to use, modify, and distribute with attribution.

---

## 🙏 Acknowledgments

- Dataset: japorton/fsl-dataset (Kaggle)
- Base Model: MobileNetV2 (Google)
- Hand Detection: MediaPipe (Google)
- Frameworks: TensorFlow, Keras, OpenCV

---

**Built with ❤️ for the Filipino deaf community**

For questions, issues, or contributions, please open an issue on GitHub.
