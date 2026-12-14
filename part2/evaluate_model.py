import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    roc_auc_score
)

from data_preparation import prepare_data

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "neural_network"

# Load trained model and prepared data
model = tf.keras.models.load_model(
    OUTPUT / "breast_cancer_model.keras"
)

(
    X_train, X_val, X_test,
    y_train, y_val, y_test,
    scaler
) = prepare_data()

# Generate predictions
probabilities = model.predict(
    X_test, verbose=0
).ravel()

predictions = (probabilities >= 0.5).astype(int)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)
auc = roc_auc_score(y_test, probabilities)

cm = confusion_matrix(
    y_test, predictions, labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()
specificity = tn / (tn + fp)

metrics = {
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "specificity": specificity,
    "f1_score": f1,
    "roc_auc": auc,
    "true_negative": tn,
    "false_positive": fp,
    "false_negative": fn,
    "true_positive": tp
}

pd.DataFrame([metrics]).to_csv(
    OUTPUT / "evaluation_metrics.csv",
    index=False
)

pd.DataFrame({
    "actual": y_test,
    "predicted": predictions,
    "malignant_probability": probabilities
}).to_csv(
    OUTPUT / "predictions.csv",
    index=False
)

report = classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["Benign", "Malignant"]
)

(OUTPUT / "classification_report.txt").write_text(report)

# Confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
).plot(ax=ax, cmap="Blues")

ax.set_title("Breast Cancer Classification")
plt.tight_layout()
plt.savefig(OUTPUT / "confusion_matrix.png", dpi=200)
plt.close()

# Load training history
history = pd.read_csv(
    OUTPUT / "training_history.csv"
)

# Accuracy graph
plt.figure(figsize=(9, 6))
plt.plot(history["epoch"], history["accuracy"],
         label="Training accuracy")
plt.plot(history["epoch"], history["val_accuracy"],
         label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "accuracy_history.png", dpi=200)
plt.close()

# Loss graph
plt.figure(figsize=(9, 6))
plt.plot(history["epoch"], history["loss"],
         label="Training loss")
plt.plot(history["epoch"], history["val_loss"],
         label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "loss_history.png", dpi=200)
plt.close()

# ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test, probabilities
)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC-AUC = {auc:.4f}")
plt.plot([0, 1], [0, 1], "--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT / "roc_curve.png", dpi=200)
plt.close()

# Display results
print("\n=== MODEL EVALUATION ===")

for name, value in metrics.items():
    print(f"{name}: {value}")

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(report)

best_epoch = history.loc[
    history["val_loss"].idxmin(), "epoch"
]

print("Best validation loss epoch:", best_epoch)

assert cm.sum() == 86
assert np.isfinite(auc)

print("\nMODEL EVALUATION PASSED")
