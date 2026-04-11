"""
Prepare the FSL dataset for training.

This script loads the dataset, splits it into training and validation sets,
and applies preprocessing and augmentation.
"""

import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Configuration
DATA_DIR = Path("dataset")
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def load_dataset(data_dir=DATA_DIR, img_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED):
    """
    Load the FSL dataset from directory structure.

    Expected structure:
        dataset/
            A/
                img1.jpg
                img2.jpg
            B/
                img1.jpg
            ...
            Z/

    Args:
        data_dir: Path to dataset directory
        img_size: Target image size (height, width)
        batch_size: Batch size for training
        seed: Random seed for reproducibility

    Returns:
        train_ds: Training dataset
        val_ds: Validation dataset
        class_names: List of class names
    """

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found at {data_dir}\n"
            "Please run download_dataset.py first."
        )

    print(f"Loading dataset from {data_dir}")

    # Load training set (80% of data)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='int'  # For sparse_categorical_crossentropy
    )

    # Load validation set (20% of data)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='int'
    )

    class_names = train_ds.class_names
    print(f"\n✓ Dataset loaded successfully!")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Training batches: {len(train_ds)}")
    print(f"Validation batches: {len(val_ds)}")

    # Calculate total images
    total_train = len(train_ds) * batch_size
    total_val = len(val_ds) * batch_size
    print(f"Training images: ~{total_train}")
    print(f"Validation images: ~{total_val}")

    # Performance optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names

def visualize_samples(dataset, class_names, num_samples=9):
    """
    Visualize sample images from the dataset.

    Args:
        dataset: TensorFlow dataset
        class_names: List of class names
        num_samples: Number of samples to display
    """
    plt.figure(figsize=(12, 12))

    # Get one batch
    images, labels = next(iter(dataset))

    for i in range(min(num_samples, len(images))):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(f"Class: {class_names[labels[i]]}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig("dataset_samples.png", dpi=150, bbox_inches='tight')
    print(f"\n✓ Sample visualization saved to 'dataset_samples.png'")
    plt.close()

def analyze_dataset(data_dir=DATA_DIR):
    """
    Analyze dataset statistics.

    Args:
        data_dir: Path to dataset directory
    """
    print("\n" + "="*60)
    print("DATASET ANALYSIS")
    print("="*60)

    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])

    class_counts = {}
    for class_dir in class_dirs:
        # Count image files
        img_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        class_counts[class_dir.name] = len(img_files)

    print(f"\nTotal classes: {len(class_counts)}")
    print(f"Total images: {sum(class_counts.values())}")
    print(f"\nImages per class:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count} images")

    # Check for imbalance
    min_count = min(class_counts.values())
    max_count = max(class_counts.values())
    print(f"\nClass balance:")
    print(f"  Min: {min_count} images")
    print(f"  Max: {max_count} images")

    if max_count / min_count > 1.2:
        print("  ⚠ Warning: Dataset is imbalanced (ratio > 1.2)")
    else:
        print("  ✓ Dataset is balanced")

if __name__ == "__main__":
    # Analyze dataset
    analyze_dataset()

    # Load and prepare dataset
    train_ds, val_ds, class_names = load_dataset()

    # Visualize samples
    visualize_samples(train_ds, class_names)

    print("\n" + "="*60)
    print("Data preparation complete!")
    print("="*60)
    print("Next step: Run train_model.py to train the classifier")
