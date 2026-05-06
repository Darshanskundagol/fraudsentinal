"""
app.py  –  Flask REST API for Fraud Detection
============================================
Endpoints:
  GET  /api/stats          → dashboard KPIs
  GET  /api/transactions   → paginated transaction list with predictions
  POST /api/predict        → single invoice fraud score
  GET  /api/feature_importance → top features
  GET  /api/risk_distribution  → chart data
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from data_cleaning import MODEL_FEATURES, run_pipeline
from predict import predict_invoice, predict_batch

BASE       = os.path.join(os.path.dirname(__file__), '..')
CLEAN_PATH = os.path.join(BASE, 'data', 'fraud_clean.csv')
MODEL_DIR  = os.path.join(BASE, 'models')
METRICS    = os.path.join(MODEL_DIR, 'metrics.json')
FEAT_PATH  = os.path.join(MODEL_DIR, 'feature_importance.csv')

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# ── boot: load clean data + predictions once ──────────────────────────────────
_df_cache: pd.DataFrame = None

def get_df() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        if not os.path.exists(CLEAN_PATH):
            run_pipeline()
        df = pd.read_csv(CLEAN_PATH)
        # add predictions (models must already be trained)
        try:
            _df_cache = predict_batch(df)
        except Exception as e:
            print(f"[warn] predict_batch failed ({e}); predictions not available")
            df['fraud_probability'] = 0.0
            df['risk_label']        = 'Low'
            df['anomaly_score']     = 0.0
            df['is_anomaly']        = False
            _df_cache = df
    return _df_cache

# ── routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return app.send_static_file('index.html')


@app.route('/api/stats')
def stats():
    df = get_df()
    total   = len(df)
    flagged = int((df['fraud_probability'] >= 0.65).sum())
    medium  = int(((df['fraud_probability'] >= 0.35) & (df['fraud_probability'] < 0.65)).sum())
    safe    = total - flagged - medium
    amount_at_risk = float(df.loc[df['fraud_probability'] >= 0.65, 'Total_Amount'].sum())

    try:
        with open(METRICS) as f:
            model_metrics = json.load(f)
    except Exception:
        model_metrics = {}

    return jsonify({
        'total_invoices':    total,
        'high_risk':         flagged,
        'medium_risk':       medium,
        'safe':              safe,
        'amount_at_risk':    round(amount_at_risk, 2),
        'fraud_rate':        round(flagged / total * 100, 2),
        'model_accuracy':    round(model_metrics.get('accuracy', 0) * 100, 2),
        'roc_auc':           round(model_metrics.get('roc_auc', 0), 3),
    })


@app.route('/api/transactions')
def transactions():
    df   = get_df()
    page = int(request.args.get('page', 1))
    size = int(request.args.get('size', 20))
    risk = request.args.get('risk', 'all')   # all | High | Medium | Low
    search = request.args.get('q', '').strip().lower()

    sub = df.copy()
    if risk != 'all':
        sub = sub[sub['risk_label'] == risk]
    if search:
        sub = sub[sub['Invoice_ID'].str.lower().str.contains(search, na=False) |
                  sub['Vendor_ID'].str.lower().str.contains(search, na=False)]

    sub = sub.sort_values('fraud_probability', ascending=False)
    total_pages = max(1, (len(sub) + size - 1) // size)
    page = min(page, total_pages)
    chunk = sub.iloc[(page - 1) * size: page * size]

    records = []
    for _, row in chunk.iterrows():
        records.append({
            'invoice_id':        row.get('Invoice_ID', ''),
            'vendor_id':         row.get('Vendor_ID', ''),
            'invoice_amount':    round(float(row.get('Invoice_Amount', 0)), 2),
            'total_amount':      round(float(row.get('Total_Amount', 0)), 2),
            'payment_status':    row.get('Payment_Status', 'Unknown'),
            'fraud_probability': round(float(row['fraud_probability']) * 100, 1),
            'risk_label':        str(row['risk_label']),
            'is_anomaly':        bool(row['is_anomaly']),
            'deviation':         round(float(row.get('Deviation_From_Avg', 0)), 2),
            'processing_days':   int(row.get('Processing_Days', 0)),
        })

    return jsonify({
        'data':        records,
        'total':       len(sub),
        'page':        page,
        'total_pages': total_pages,
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    invoice = request.json or {}
    result  = predict_invoice(invoice)
    return jsonify(result)


@app.route('/api/feature_importance')
def feature_importance():
    try:
        fi = pd.read_csv(FEAT_PATH)
        return jsonify(fi.head(10).to_dict(orient='records'))
    except Exception:
        return jsonify([])


@app.route('/api/risk_distribution')
def risk_distribution():
    df = get_df()
    counts = df['risk_label'].value_counts().to_dict()
    return jsonify({
        'High':   int(counts.get('High', 0)),
        'Medium': int(counts.get('Medium', 0)),
        'Low':    int(counts.get('Low', 0)),
    })


@app.route('/api/monthly_trend')
def monthly_trend():
    df = get_df().copy()
    df['Invoice_Month'] = df.get('Invoice_Month', pd.Series([0] * len(df)))
    trend = (
        df.groupby('Invoice_Month')
        .agg(total=('Invoice_ID', 'count'),
             high_risk=('fraud_probability', lambda x: (x >= 0.65).sum()))
        .reset_index()
    )
    return jsonify(trend.to_dict(orient='records'))


if __name__ == '__main__':
    # Ensure data + models exist before serving
    print("Starting Fraud Detection API …")
    _ = get_df()
    app.run(debug=True, host='0.0.0.0', port=5000)
