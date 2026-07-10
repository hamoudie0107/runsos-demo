"""
RunSOS - ML Anomaly Classifier (prototype)
============================================
A real trained model, not just thresholds. This is the "AI-based classifier"
the SRS (3.5.3) earmarks as the eventual upgrade path from rule-based logic.

Approach:
  1. Slice telemetry into overlapping time windows.
  2. Engineer features per window (mean/std/min/max/slope for each vital).
  3. Label each window using the ground-truth event intervals from
     data_generator.py (multi-class: normal / tachycardia / bradycardia /
     desaturation / fall / inactivity).
  4. Train a RandomForestClassifier, evaluate on a held-out test split,
     and save the trained model.

This is trained on synthetic data (we have no real patient data yet), so
treat the reported accuracy as a validation that the *pipeline* works, not
as a clinical performance claim. The architecture -- windowing, feature
extraction, multi-class classification, confidence scores -- is what we'd
carry forward once real device data is available to retrain on.
"""

import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib

WINDOW_SAMPLES = 12   # 60s at 5s sampling
STRIDE = 4            # 20s stride between windows


def label_for_window(center_ts, ground_truth):
    for ev in ground_truth:
        start = pd.Timestamp(ev["start_ts"])
        end = start + pd.Timedelta(minutes=ev["duration_min"])
        if start <= center_ts <= end:
            return ev["type"]
    return "normal"


def build_features(df, ground_truth):
    rows = []
    labels = []
    n = len(df)
    for start in range(0, n - WINDOW_SAMPLES, STRIDE):
        end = start + WINDOW_SAMPLES
        w = df.iloc[start:end]
        center_ts = w["timestamp"].iloc[len(w) // 2]

        feat = {}
        for col in ["hr_bpm", "spo2_pct", "temp_c", "motion_g"]:
            vals = w[col].to_numpy()
            feat[f"{col}_mean"] = vals.mean()
            feat[f"{col}_std"] = vals.std()
            feat[f"{col}_min"] = vals.min()
            feat[f"{col}_max"] = vals.max()
            feat[f"{col}_slope"] = np.polyfit(np.arange(len(vals)), vals, 1)[0]

        rows.append(feat)
        labels.append(label_for_window(center_ts, ground_truth))
    return pd.DataFrame(rows), np.array(labels), n


if __name__ == "__main__":
    df = pd.read_csv("telemetry.csv", parse_dates=["timestamp"])
    with open("ground_truth.json") as f:
        ground_truth = json.load(f)

    X, y, n_samples = build_features(df, ground_truth)
    print(f"Built {len(X)} windows from {n_samples} telemetry samples")
    print("Class distribution:\n", pd.Series(y).value_counts(), "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("=== Held-out test performance ===")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("Confusion matrix (rows=true, cols=predicted):")
    labels_order = sorted(set(y))
    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    print(pd.DataFrame(cm, index=labels_order, columns=labels_order))

    # feature importance (top 8)
    importances = pd.Series(clf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nTop features by importance:")
    print(importances.head(8))

    joblib.dump(clf, "ml_anomaly_model.joblib")

    # Run inference on the FULL dataset and export windowed predictions
    # (used to cross-check against the rule-based classifier's events)
    probs = clf.predict_proba(X)
    pred_labels = clf.predict(X)
    confidences = probs.max(axis=1)

    export = []
    n = n_samples
    for i, start in enumerate(range(0, n - WINDOW_SAMPLES, STRIDE)):
        end = start + WINDOW_SAMPLES
        center_ts = df["timestamp"].iloc[start + WINDOW_SAMPLES // 2]
        if pred_labels[i] != "normal":
            export.append({
                "ts": str(center_ts),
                "ml_predicted_type": pred_labels[i],
                "ml_confidence": round(float(confidences[i]), 3),
            })

    with open("ml_predictions.json", "w") as f:
        json.dump(export, f, indent=2)
    print(f"\nSaved model to ml_anomaly_model.joblib")
    print(f"Saved {len(export)} non-normal window predictions to ml_predictions.json")
