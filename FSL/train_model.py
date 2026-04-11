"""
Train the FSL alphabet recognition model.

Uses transfer learning with MobileNetV2 for efficient mobile deployment.
Includes data augmentation and best practices for model training.
"""

import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import json
from datetime import datetime

# Configuration
DATA_DIR = Path("dataset")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 20
LEARNING_RATE = 0.001

def create_data_pipeline():
    """
    Create training and validation data pipelines.

    Returns:
        train_ds: Training dataset
        val_ds: Validation dataset
        class_names: List of class names
    """
    print("Loading dataset...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode='int'
    )

    class_names = train_ds.class_names

    # Performance optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    print(f"✓ Dataset loaded: {len(class_names)} classes")

    return train_ds, val_ds, class_names

def create_model(num_classes):
    """
    Create FSL recognition model using transfer learning.

    Architecture:
        - MobileNetV2 base (pretrained on ImageNet)
        - Data augmentation layer
        - Global average pooling
        - Dropout for regularization
        - Dense output layer

    Args:
        num_classes: Number of output classes

    Returns:
        model: Compiled Keras model
    """
    print("\nBuilding model...")

    # Data augmentation
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
    ], name="data_augmentation")

    # Base model: MobileNetV2
    # Chosen for mobile deployment (small size, fast inference)
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # Freeze base model initially

    # Build model
    inputs = tf.keras.Input(shape=(224, 224, 3))

    # Augmentation (only applied during training)
    x = data_augmentation(inputs)

    # Preprocessing for MobileNetV2
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    # Base model
    x = base_model(x, training=False)

    # Classification head
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)

    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print(f"✓ Model created")
    print(f"  Total params: {model.count_params():,}")
    print(f"  Trainable params: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

    return model

def plot_training_history(history, save_path="training_history.png"):
    """
    Plot training and validation accuracy/loss.

    Args:
        history: Keras training history
        save_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy plot
    ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Loss plot
    ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Training history saved to '{save_path}'")
    plt.close()

def train():
    """
    Main training function.
    """
    print("="*60)
    print("FSL ALPHABET RECOGNITION - MODEL TRAINING")
    print("="*60)

    # Load data
    train_ds, val_ds, class_names = create_data_pipeline()
    num_classes = len(class_names)

    # Create model
    model = create_model(num_classes)

    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            "fsl_letters_best.keras",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]

    # Train model
    print(f"\nStarting training for {EPOCHS} epochs...")
    print("-" * 60)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Save final model
    model.save("fsl_letters_final.keras")
    print(f"\n✓ Final model saved to 'fsl_letters_final.keras'")
    print(f"✓ Best model saved to 'fsl_letters_best.keras'")

    # Save class names
    with open("class_names.json", "w") as f:
        json.dump(class_names, f)
    print(f"✓ Class names saved to 'class_names.json'")

    # Save training metadata
    metadata = {
        "training_date": datetime.now().isoformat(),
        "num_classes": num_classes,
        "class_names": class_names,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs_trained": len(history.history['loss']),
        "final_train_accuracy": float(history.history['accuracy'][-1]),
        "final_val_accuracy": float(history.history['val_accuracy'][-1]),
        "best_val_accuracy": float(max(history.history['val_accuracy']))
    }

    with open("training_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Training metadata saved to 'training_metadata.json'")

    # Plot training history
    plot_training_history(history)

    # Print summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"Best validation accuracy: {metadata['best_val_accuracy']:.4f}")
    print(f"Final validation accuracy: {metadata['final_val_accuracy']:.4f}")
    print("\nNext steps:")
    print("1. Run evaluate_model.py to see detailed evaluation metrics")
    print("2. Run convert_to_tflite.py to create mobile model")
    print("3. Run realtime_inference.py to test with webcam")

if __name__ == "__main__":
    train()
