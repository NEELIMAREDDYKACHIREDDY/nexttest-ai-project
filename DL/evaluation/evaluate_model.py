import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# Load trained LSTM model
model = tf.keras.models.load_model(
    "DL/models/pipeline_lstm.keras"
)

# Load test data
data = np.load("DL/datasets/processed/lstm_data.npz")

X_test = data["X_test"]
y_test = data["y_test"]

# Predict pipeline failures
probabilities = model.predict(X_test, verbose=0).ravel()
predictions = (probabilities >= 0.5).astype(int)

# Calculate metrics
print("\n===== NEXTTEST AI - DL EVALUATION =====")

print("Accuracy :", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions, zero_division=0))
print("Recall   :", recall_score(y_test, predictions, zero_division=0))
print("F1 Score :", f1_score(y_test, predictions, zero_division=0))
print("ROC-AUC  :", roc_auc_score(y_test, probabilities))

# Classification report
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Success", "Failure"],
    zero_division=0
))

# Create results folder
os.makedirs("DL/evaluation/results", exist_ok=True)

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Success", "Failure"]
)

display.plot()
plt.title("NextTest AI - Confusion Matrix")
plt.savefig("DL/evaluation/results/confusion_matrix.png")
plt.show()

# ROC Curve
RocCurveDisplay.from_predictions(y_test, probabilities)
plt.title("NextTest AI - ROC Curve")
plt.savefig("DL/evaluation/results/roc_curve.png")
plt.show()

print("\nEvaluation completed successfully!")
