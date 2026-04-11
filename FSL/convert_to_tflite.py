import tensorflow as tf
import numpy as np

# ── LOAD KERAS MODEL ──────────────────────────────────────────────────────
model = tf.keras.models.load_model("fsl_letters_best.keras")

# ── CONVERT (with dynamic-range quantization for ~4× size reduction) ──────
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Optional: full int8 quantization (needs representative data)
# def representative_dataset():
#     for images, _ in val_ds.take(100):
#         yield [images]
# converter.representative_dataset = representative_dataset
# converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
# converter.inference_input_type  = tf.uint8
# converter.inference_output_type = tf.uint8

tflite_model = converter.convert()

OUTPUT_PATH = "fsl_letters.tflite"
with open(OUTPUT_PATH, "wb") as f:
    f.write(tflite_model)

print(f"TFLite model saved → {OUTPUT_PATH}")
print(f"Size: {len(tflite_model) / 1024:.1f} KB")

# ── QUICK SANITY CHECK ────────────────────────────────────────────────────
interpreter = tf.lite.Interpreter(model_path=OUTPUT_PATH)
interpreter.allocate_tensors()
inp  = interpreter.get_input_details()
outp = interpreter.get_output_details()
print("Input  shape:", inp[0]["shape"])
print("Output shape:", outp[0]["shape"])

# Feed a random image to confirm it runs without error
dummy = np.random.rand(1, 224, 224, 3).astype("float32")
interpreter.set_tensor(inp[0]["index"], dummy)
interpreter.invoke()
out = interpreter.get_tensor(outp[0]["index"])
print("Output (random input):", out.shape, "sum:", out.sum().round(4), "← should be ~1.0")
    else:
        print("✓ Standard conversion (no quantization)")

    # Convert model
    print("Converting... (this may take a minute)")
    tflite_model = converter.convert()

    # Save model
    with open(output_path, 'wb') as f:
        f.write(tflite_model)

    # Get file size
    file_size = Path(output_path).stat().st_size
    print(f"✓ Model saved to '{output_path}'")
    print(f"  File size: {file_size / 1024 / 1024:.2f} MB ({file_size:,} bytes)")

    return tflite_model

def test_tflite_model(tflite_model_path, test_image=None):
    """
    Test TFLite model to verify it works correctly.

    Args:
        tflite_model_path: Path to TFLite model
        test_image: Optional test image (numpy array)

    Returns:
        predictions: Model predictions
    """
    print(f"\nTesting TFLite model '{tflite_model_path}'...")

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()

    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print(f"✓ Model loaded")
    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Output shape: {output_details[0]['shape']}")

    # Create dummy test image if none provided
    if test_image is None:
        input_shape = input_details[0]['shape']
        test_image = np.random.rand(*input_shape).astype(np.float32)
        print(f"  Using random test image: {test_image.shape}")

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], test_image)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])

    print(f"✓ Inference successful")
    print(f"  Output shape: {predictions.shape}")
    print(f"  Predicted class: {np.argmax(predictions[0])}")
    print(f"  Confidence: {np.max(predictions[0]):.4f}")

    return predictions

def compare_models(keras_model_path, tflite_model_path, num_tests=10):
    """
    Compare Keras and TFLite model outputs to verify conversion accuracy.

    Args:
        keras_model_path: Path to Keras model
        tflite_model_path: Path to TFLite model
        num_tests: Number of random test images

    Returns:
        avg_diff: Average difference between predictions
    """
    print(f"\nComparing Keras and TFLite models...")

    # Load Keras model
    keras_model = tf.keras.models.load_model(keras_model_path)

    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Test with random images
    differences = []

    for i in range(num_tests):
        # Create random test image
        test_image = np.random.rand(1, 224, 224, 3).astype(np.float32)

        # Keras prediction
        keras_pred = keras_model.predict(test_image, verbose=0)[0]

        # TFLite prediction
        interpreter.set_tensor(input_details[0]['index'], test_image)
        interpreter.invoke()
        tflite_pred = interpreter.get_tensor(output_details[0]['index'])[0]

        # Calculate difference
        diff = np.mean(np.abs(keras_pred - tflite_pred))
        differences.append(diff)

    avg_diff = np.mean(differences)
    max_diff = np.max(differences)

    print(f"✓ Comparison complete ({num_tests} random images)")
    print(f"  Average difference: {avg_diff:.6f}")
    print(f"  Maximum difference: {max_diff:.6f}")

    if avg_diff < 0.001:
        print(f"  ✓ Models are nearly identical (excellent conversion)")
    elif avg_diff < 0.01:
        print(f"  ✓ Models are very similar (good conversion)")
    else:
        print(f"  ⚠ Models show some difference (may be due to quantization)")

    return avg_diff

def generate_metadata(model_paths):
    """
    Generate metadata file for mobile deployment.

    Args:
        model_paths: Dictionary of model paths and their file sizes
    """
    metadata = {
        "model_info": {
            "name": "FSL Alphabet Recognition",
            "version": "1.0",
            "description": "Filipino Sign Language alphabet recognition (A-Z)",
            "num_classes": 26,
            "input_shape": [1, 224, 224, 3],
            "input_type": "float32",
            "output_shape": [1, 26],
            "output_type": "float32"
        },
        "models": model_paths,
        "usage": {
            "preprocessing": "Resize image to 224x224, convert to RGB, normalize to [0, 1]",
            "postprocessing": "Apply softmax (if not already applied), get argmax for class prediction",
            "labels": [chr(i) for i in range(ord('A'), ord('Z') + 1)]
        },
        "mobile_integration": {
            "android": {
                "runtime": "TensorFlow Lite / LiteRT",
                "dependencies": "org.tensorflow:tensorflow-lite:2.14.0",
                "example_code": "See android_integration_notes.md"
            },
            "ios": {
                "runtime": "TensorFlow Lite",
                "dependencies": "TensorFlowLiteSwift",
                "example_code": "See ios_integration_notes.md"
            }
        }
    }

    with open("model_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"✓ Metadata saved to 'model_metadata.json'")

def main():
    """
    Main conversion function.
    """
    print("="*60)
    print("TENSORFLOW LITE CONVERSION")
    print("="*60)

    # Check if Keras model exists
    if not Path(MODEL_PATH).exists():
        print(f"✗ Model not found at '{MODEL_PATH}'")
        print("Please run train_model.py first.")
        return

    model_paths = {}

    # Convert to standard TFLite
    print("\n1. Converting to standard TFLite...")
    convert_to_tflite(MODEL_PATH, TFLITE_MODEL_PATH, quantize=False)
    test_tflite_model(TFLITE_MODEL_PATH)
    model_paths["standard"] = {
        "path": TFLITE_MODEL_PATH,
        "size_mb": Path(TFLITE_MODEL_PATH).stat().st_size / 1024 / 1024
    }

    # Convert to quantized TFLite
    print("\n2. Converting to quantized TFLite...")
    convert_to_tflite(MODEL_PATH, TFLITE_QUANTIZED_PATH, quantize=True)
    test_tflite_model(TFLITE_QUANTIZED_PATH)
    model_paths["quantized"] = {
        "path": TFLITE_QUANTIZED_PATH,
        "size_mb": Path(TFLITE_QUANTIZED_PATH).stat().st_size / 1024 / 1024
    }

    # Compare models
    print("\n3. Comparing standard model...")
    compare_models(MODEL_PATH, TFLITE_MODEL_PATH)

    print("\n4. Comparing quantized model...")
    compare_models(MODEL_PATH, TFLITE_QUANTIZED_PATH)

    # Generate metadata
    print("\n5. Generating metadata...")
    generate_metadata(model_paths)

    # Summary
    print("\n" + "="*60)
    print("CONVERSION COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print(f"  1. {TFLITE_MODEL_PATH} ({model_paths['standard']['size_mb']:.2f} MB)")
    print(f"  2. {TFLITE_QUANTIZED_PATH} ({model_paths['quantized']['size_mb']:.2f} MB)")
    print(f"  3. model_metadata.json")

    print("\nRecommendation:")
    size_reduction = (1 - model_paths['quantized']['size_mb'] / model_paths['standard']['size_mb']) * 100
    print(f"  Quantized model is {size_reduction:.1f}% smaller")
    print(f"  Use quantized model for mobile deployment unless accuracy loss is unacceptable")

    print("\nNext steps:")
    print("  1. Test both models on real device")
    print("  2. Integrate into Android app using TensorFlow Lite")
    print("  3. See android_integration_example.txt for sample code")

if __name__ == "__main__":
    main()
