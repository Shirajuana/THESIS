import tensorflow as tf
from prepare_data import load_datasets

# ── CONFIG ──────────────────────────────────────────────────────────────
EPOCHS     = 20
MODEL_PATH = "fsl_letters_best.keras"
FINAL_PATH = "fsl_letters_final.keras"
# ────────────────────────────────────────────────────────────────────────

train_ds, val_ds, class_names = load_datasets()
num_classes = len(class_names)

# ── DATA AUGMENTATION ───────────────────────────────────────────────────
# Small augmentation keeps the model from overfitting the 450-image classes
augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.1),
], name="augmentation")

# ── MODEL ────────────────────────────────────────────────────────────────
# MobileNetV2 pretrained on ImageNet → fast, lightweight, TFLite-friendly
base = tf.keras.applications.MobileNetV2(
    input_shape = (224, 224, 3),
    include_top = False,
    weights     = "imagenet",
)
base.trainable = False  # freeze base for initial training

inputs  = tf.keras.Input(shape=(224, 224, 3))
x       = augment(inputs)
x       = tf.keras.applications.mobilenet_v2.preprocess_input(x)  # scales to [-1, 1]
x       = base(x, training=False)
x       = tf.keras.layers.GlobalAveragePooling2D()(x)
x       = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)
model.summary()

model.compile(
    optimizer = "adam",
    loss      = "sparse_categorical_crossentropy",
    metrics   = ["accuracy"],
)

# ── CALLBACKS ────────────────────────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH, save_best_only=True, monitor="val_accuracy"
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
    ),
]

# ── PHASE 1: FROZEN BASE ─────────────────────────────────────────────────
print("\n=== Phase 1: training head only ===")
history = model.fit(
    train_ds,
    validation_data = val_ds,
    epochs          = EPOCHS,
    callbacks       = callbacks,
)

# ── PHASE 2: FINE-TUNE TOP LAYERS ────────────────────────────────────────
# Unfreeze the last 30 layers of MobileNetV2 for a second pass at lower LR
print("\n=== Phase 2: fine-tuning top layers ===")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer = tf.keras.optimizers.Adam(1e-5),
    loss      = "sparse_categorical_crossentropy",
    metrics   = ["accuracy"],
)

model.fit(
    train_ds,
    validation_data = val_ds,
    epochs          = 10,
    callbacks       = callbacks,
)

model.save(FINAL_PATH)
print(f"\nFinal model saved → {FINAL_PATH}")
print(f"Best  model saved → {MODEL_PATH}")
print("Class order:", class_names)
