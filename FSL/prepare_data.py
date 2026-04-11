import tensorflow as tf
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────────────
DATA_DIR   = Path("dataset")   # folder with A/, B/, … Z/ subfolders
IMG_SIZE   = (224, 224)
BATCH_SIZE = 32
SEED       = 42
# ────────────────────────────────────────────────────────────────────────

def load_datasets():
    """
    Load the FSL alphabet dataset from disk using Keras utilities.
    Returns (train_ds, val_ds, class_names).
    80 % training / 20 % validation split, same seed so both calls agree.
    """
    common = dict(
        directory    = DATA_DIR,
        image_size   = IMG_SIZE,
        batch_size   = BATCH_SIZE,
        validation_split = 0.2,
        seed         = SEED,
    )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        subset = "training", **common
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        subset = "validation", **common
    )

    class_names = train_ds.class_names
    print(f"Classes ({len(class_names)}): {class_names}")

    # Prefetch so GPU is never waiting on disk I/O
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds   = val_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names


if __name__ == "__main__":
    train_ds, val_ds, class_names = load_datasets()
    print("Train batches :", len(train_ds))
    print("Val   batches :", len(val_ds))
