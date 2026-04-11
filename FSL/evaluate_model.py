import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from prepare_data import load_datasets

# ── LOAD ──────────────────────────────────────────────────────────────────
_, val_ds, class_names = load_datasets()

# shuffle=False is crucial — labels must stay in order for evaluation
val_ds_ordered = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split = 0.2,
    subset           = "validation",
    seed             = 42,
    image_size       = (224, 224),
    batch_size       = 32,
    shuffle          = False,
)

model = tf.keras.models.load_model("fsl_letters_best.keras")

# ── PREDICT ───────────────────────────────────────────────────────────────
y_true       = np.concatenate([y.numpy() for _, y in val_ds_ordered])
y_pred_probs = model.predict(val_ds_ordered, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)

# ── REPORT ────────────────────────────────────────────────────────────────
print("\nClassification Report")
print("=" * 60)
print(classification_report(y_true, y_pred, target_names=class_names))

# ── CONFUSION MATRIX PLOT ─────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(16, 14))
disp.plot(ax=ax, colorbar=False, cmap="Blues")
plt.title("FSL Letter Recognition — Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()
print("Confusion matrix saved → confusion_matrix.png")
