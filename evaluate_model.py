"""
Evaluate Isolation Forest Model Accuracy
Compares model predictions against ground truth labels
"""

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Load the results CSV
df = pd.read_csv("risk_scored_sessions.csv")

# Map Isolation Forest predictions to match ground truth format
# Isolation Forest: -1 = anomaly, 1 = normal
# Ground truth: 1 = anomaly, 0 = normal
df['prediction_mapped'] = df['prediction'].map({-1: 1, 1: 0})

# Ground truth labels
y_true = df['anomalousActivity']
y_pred = df['prediction_mapped']

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

print("=" * 60)
print("MODEL EVALUATION METRICS")
print("=" * 60)
print(f"\nAccuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)
print(f"\n                Predicted")
print(f"              Normal  Anomaly")
print(f"Actual Normal   {tn:4d}    {fp:4d}")
print(f"       Anomaly  {fn:4d}    {tp:4d}")

print("\n" + "=" * 60)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 60)
print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly']))

# Additional statistics
total = len(df)
actual_anomalies = (y_true == 1).sum()
predicted_anomalies = (y_pred == 1).sum()

print("\n" + "=" * 60)
print("DATA SUMMARY")
print("=" * 60)
print(f"Total records: {total}")
print(f"Actual anomalies: {actual_anomalies} ({actual_anomalies/total*100:.2f}%)")
print(f"Predicted anomalies: {predicted_anomalies} ({predicted_anomalies/total*100:.2f}%)")
print(f"True Positives (correctly detected anomalies): {tp}")
print(f"False Positives (normal flagged as anomaly): {fp}")
print(f"False Negatives (missed anomalies): {fn}")
print(f"True Negatives (correctly identified normal): {tn}")
