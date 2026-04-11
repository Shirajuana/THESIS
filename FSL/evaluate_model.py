"""
Evaluate the trained FSL model.

Generates:
- Classification report (precision, recall, F1-score)
- Confusion matrix
- Per-class accuracy analysis
"""

import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Configuration
DATA_DIR = Path("dataset")
MODEL_PATH = "fsl_letters_best.keras"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def load_validation_data():
    """
    Load validation dataset.

    Returns:
        val_ds: Validation dataset
        class_names: List of class names
    """
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,  # Important for evaluation
        label_mode='int'
    )

    class_names = val_ds.class_names
    return val_ds, class_names

def plot_confusion_matrix(cm, class_names, save_path="confusion_matrix.png"):
    """
    Plot confusion matrix as a heatmap.

    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save the plot
    """
    plt.figure(figsize=(14, 12))

    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Frequency'}
    )

    plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to '{save_path}'")
    plt.close()

def plot_per_class_accuracy(cm, class_names, save_path="per_class_accuracy.png"):
    """
    Plot per-class accuracy bar chart.

    Args:
        cm: Confusion matrix
        class_names: List of class names
        save_path: Path to save the plot
    """
    # Calculate per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    # Sort by accuracy
    sorted_indices = np.argsort(per_class_acc)
    sorted_classes = [class_names[i] for i in sorted_indices]
    sorted_acc = per_class_acc[sorted_indices]

    # Create color map (red for low, green for high)
    colors = plt.cm.RdYlGn(sorted_acc)

    plt.figure(figsize=(14, 8))
    bars = plt.barh(sorted_classes, sorted_acc, color=colors)

    # Add percentage labels
    for i, (bar, acc) in enumerate(zip(bars, sorted_acc)):
        plt.text(acc + 0.01, i, f'{acc:.1%}',
                va='center', fontsize=9, fontweight='bold')

    plt.xlabel('Accuracy', fontsize=12)
    plt.ylabel('Class', fontsize=12)
    plt.title('Per-Class Accuracy', fontsize=16, fontweight='bold', pad=20)
    plt.xlim(0, 1.1)
    plt.axvline(x=0.9, color='green', linestyle='--', alpha=0.3, label='90% threshold')
    plt.grid(axis='x', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Per-class accuracy plot saved to '{save_path}'")
    plt.close()

    return per_class_acc

def evaluate():
    """
    Main evaluation function.
    """
    print("="*60)
    print("FSL ALPHABET RECOGNITION - MODEL EVALUATION")
    print("="*60)

    # Check if model exists
    if not Path(MODEL_PATH).exists():
        print(f"✗ Model not found at '{MODEL_PATH}'")
        print("Please run train_model.py first.")
        return

    # Load model
    print(f"\nLoading model from '{MODEL_PATH}'...")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✓ Model loaded")

    # Load validation data
    print("\nLoading validation dataset...")
    val_ds, class_names = load_validation_data()
    print(f"✓ Validation dataset loaded: {len(class_names)} classes")

    # Get true labels
    print("\nExtracting true labels...")
    y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)

    # Get predictions
    print("Generating predictions...")
    y_pred_probs = model.predict(val_ds, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Overall accuracy
    accuracy = np.mean(y_pred == y_true)
    print(f"\n{'='*60}")
    print(f"OVERALL ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'='*60}")

    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )
    print(report)

    # Save classification report
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True
    )
    with open("classification_report.json", "w") as f:
        json.dump(report_dict, f, indent=2)
    print("✓ Classification report saved to 'classification_report.json'")

    # Confusion matrix
    print("\nGenerating confusion matrix...")
    cm = confusion_matrix(y_true, y_pred)

    # Plot confusion matrix
    plot_confusion_matrix(cm, class_names)

    # Plot per-class accuracy
    per_class_acc = plot_per_class_accuracy(cm, class_names)

    # Find problematic classes
    print("\n" + "="*60)
    print("ANALYSIS")
    print("="*60)

    # Best performing classes
    best_indices = np.argsort(per_class_acc)[-5:][::-1]
    print("\nTop 5 best performing classes:")
    for i, idx in enumerate(best_indices, 1):
        print(f"  {i}. {class_names[idx]}: {per_class_acc[idx]:.2%}")

    # Worst performing classes
    worst_indices = np.argsort(per_class_acc)[:5]
    print("\nTop 5 classes needing improvement:")
    for i, idx in enumerate(worst_indices, 1):
        print(f"  {i}. {class_names[idx]}: {per_class_acc[idx]:.2%}")

    # Find common confusions
    print("\nMost common confusions:")
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)

    top_confusions = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm_no_diag[i, j] > 0:
                top_confusions.append((cm_no_diag[i, j], class_names[i], class_names[j]))

    top_confusions.sort(reverse=True)
    for count, true_label, pred_label in top_confusions[:10]:
        print(f"  {true_label} → {pred_label}: {count} times")

    # Save evaluation summary
    eval_summary = {
        "model_path": MODEL_PATH,
        "overall_accuracy": float(accuracy),
        "num_classes": len(class_names),
        "total_samples": len(y_true),
        "per_class_accuracy": {
            class_names[i]: float(per_class_acc[i])
            for i in range(len(class_names))
        },
        "best_classes": {
            class_names[i]: float(per_class_acc[i])
            for i in best_indices
        },
        "worst_classes": {
            class_names[i]: float(per_class_acc[i])
            for i in worst_indices
        }
    }

    with open("evaluation_summary.json", "w") as f:
        json.dump(eval_summary, f, indent=2)
    print("\n✓ Evaluation summary saved to 'evaluation_summary.json'")

    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60)
    print("\nGenerated files:")
    print("  - confusion_matrix.png")
    print("  - per_class_accuracy.png")
    print("  - classification_report.json")
    print("  - evaluation_summary.json")
    print("\nNext step: Run realtime_inference.py to test with webcam")

if __name__ == "__main__":
    evaluate()
