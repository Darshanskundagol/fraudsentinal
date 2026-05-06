"""
model_training.py
-----------------
Trains two complementary fraud-detection models:
  1. RandomForestClassifier   – supervised (uses Fraud_Flag labels)
  2. IsolationForest          – unsupervised anomaly detector

Saves both to models/ as .pkl files alongside a feature-importance CSV.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
)

# ── local import ──────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, os.path.dirname(__file__))
from data_cleaning import run_pipeline, MODEL_FEATURES

BASE = os.path.join(os.path.dirname(__file__), '..')
CLEAN_PATH  = os.path.join(BASE, 'data', 'fraud_clean.csv')
MODEL_DIR   = os.path.join(BASE, 'models')
RF_PATH     = os.path.join(MODEL_DIR, 'rf_model.pkl')
ISO_PATH    = os.path.join(MODEL_DIR, 'iso_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
METRICS_PATH= os.path.join(MODEL_DIR, 'metrics.json')
FEAT_PATH   = os.path.join(MODEL_DIR, 'feature_importance.csv')

os.makedirs(MODEL_DIR, exist_ok=True)

# ── helpers ───────────────────────────────────────────────────────────────────
def load_or_clean() -> pd.DataFrame:
    if not os.path.exists(CLEAN_PATH):
        print("[prep]  Clean dataset missing – running pipeline …")
        run_pipeline()
    return pd.read_csv(CLEAN_PATH)


def train_random_forest(X_train, y_train, X_test, y_test):
    print("[rf]    Training RandomForestClassifier …")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred  = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    metrics = {
        'roc_auc':          float(roc_auc_score(y_test, y_proba)),
        'avg_precision':    float(average_precision_score(y_test, y_proba)),
        'accuracy':         float(report['accuracy']),
        'precision_fraud':  float(report['1']['precision']),
        'recall_fraud':     float(report['1']['recall']),
        'f1_fraud':         float(report['1']['f1-score']),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
    }
    print(f"[rf]    ROC-AUC={metrics['roc_auc']:.3f}  "
          f"F1(fraud)={metrics['f1_fraud']:.3f}")
    return rf, metrics


def train_isolation_forest(X_all):
    print("[iso]   Training IsolationForest …")
    iso = IsolationForest(
        n_estimators=200,
        contamination=0.12,   # ~12% estimated fraud rate
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_all)
    return iso


def save_feature_importance(rf, feature_names):
    imp = pd.DataFrame({
        'feature':   feature_names,
        'importance': rf.feature_importances_,
    }).sort_values('importance', ascending=False)
    imp.to_csv(FEAT_PATH, index=False)
    print("[feat]  Top-5 features:")
    print(imp.head(5).to_string(index=False))


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    df = load_or_clean()

    # Ensure all model features exist
    missing = [f for f in MODEL_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing features after cleaning: {missing}")

    X = df[MODEL_FEATURES].values
    y = df['Fraud_Flag'].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train / test split (stratified)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train models
    rf, metrics = train_random_forest(X_tr, y_tr, X_te, y_te)
    iso         = train_isolation_forest(X_scaled)

    # Save artefacts
    joblib.dump(rf,     RF_PATH)
    joblib.dump(iso,    ISO_PATH)
    joblib.dump(scaler, SCALER_PATH)

    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)

    save_feature_importance(rf, MODEL_FEATURES)

    print(f"\n[done]  All artefacts saved to {MODEL_DIR}/")
    return rf, iso, scaler, metrics


if __name__ == '__main__':
    main()
