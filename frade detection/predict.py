"""
predict.py
----------
Loads the trained models and predicts fraud risk for new invoices.
Can be used:
  • as a module  →  predict_invoice({...})
  • from the CLI →  python predict.py invoice.json
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(__file__))
from data_cleaning import MODEL_FEATURES

BASE        = os.path.join(os.path.dirname(__file__), '..')
MODEL_DIR   = os.path.join(BASE, 'models')
RF_PATH     = os.path.join(MODEL_DIR, 'rf_model.pkl')
ISO_PATH    = os.path.join(MODEL_DIR, 'iso_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

# ── load once ─────────────────────────────────────────────────────────────────
_rf, _iso, _scaler = None, None, None

def _load_models():
    global _rf, _iso, _scaler
    if _rf is None:
        _rf     = joblib.load(RF_PATH)
        _iso    = joblib.load(ISO_PATH)
        _scaler = joblib.load(SCALER_PATH)

# ── public API ────────────────────────────────────────────────────────────────
def predict_invoice(invoice: dict) -> dict:
    """
    invoice: dict with keys from MODEL_FEATURES (or a superset).
    Returns:
        {
          'fraud_probability': float,   # 0-1 from RF
          'risk_label':        str,     # 'Low' | 'Medium' | 'High'
          'anomaly_score':     float,   # IsolationForest score (lower = more anomalous)
          'is_anomaly':        bool,
        }
    """
    _load_models()

    # Build feature row
    row = [float(invoice.get(f, 0)) for f in MODEL_FEATURES]
    X   = np.array([row])
    Xs  = _scaler.transform(X)

    prob      = float(_rf.predict_proba(Xs)[0, 1])
    iso_score = float(_iso.score_samples(Xs)[0])
    is_anomaly = _iso.predict(Xs)[0] == -1

    if prob >= 0.65:
        label = 'High'
    elif prob >= 0.35:
        label = 'Medium'
    else:
        label = 'Low'

    return {
        'fraud_probability': round(prob, 4),
        'risk_label':        label,
        'anomaly_score':     round(iso_score, 4),
        'is_anomaly':        bool(is_anomaly),
    }


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Add prediction columns to a DataFrame that contains MODEL_FEATURES."""
    _load_models()
    X  = df[MODEL_FEATURES].fillna(0).values
    Xs = _scaler.transform(X)

    probs  = _rf.predict_proba(Xs)[:, 1]
    iso_sc = _iso.score_samples(Xs)
    anom   = _iso.predict(Xs) == -1

    df = df.copy()
    df['fraud_probability'] = probs.round(4)
    df['risk_label'] = pd.cut(
        probs, bins=[-np.inf, 0.35, 0.65, np.inf],
        labels=['Low', 'Medium', 'High']
    )
    df['anomaly_score'] = iso_sc.round(4)
    df['is_anomaly']    = anom
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <invoice_json_file>")
        sys.exit(1)

    with open(sys.argv[1]) as f:
        invoice = json.load(f)

    result = predict_invoice(invoice)
    print(json.dumps(result, indent=2))
