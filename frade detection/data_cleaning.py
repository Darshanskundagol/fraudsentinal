"""
data_cleaning.py
----------------
Cleans the raw fraud invoice dataset:
  - Standardises Fraud_Flag to binary 0/1
  - Imputes missing numeric values with median
  - Fills missing categoricals with 'Unknown'
  - Parses dates and derives date-based features
  - Saves clean CSV to data/fraud_clean.csv
"""

import pandas as pd
import numpy as np
import os

RAW_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data', 'fraud_dirty.csv')
CLEAN_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'fraud_clean.csv')

# ── 1. Load ──────────────────────────────────────────────────────────────────
def load_raw(path=RAW_PATH):
    df = pd.read_csv(path)
    print(f"[load]  {len(df):,} rows, {df.shape[1]} columns")
    return df

# ── 2. Standardise Fraud_Flag ─────────────────────────────────────────────────
FRAUD_MAP = {
    # Positive / fraud
    'yes': 1, 'y': 1, '1': 1, '1 ': 1, 'true': 1, 'true ': 1,
    'high': 1, 'risk': 1,
    # Negative / safe
    'no': 0, 'no ': 0, 'n': 0, '0': 0, '0 ': 0, 'false': 0, 'false ': 0,
    'low': 0, 'safe': 0,
}

def clean_fraud_flag(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Fraud_Flag'] = (
        df['Fraud_Flag']
        .astype(str)
        .str.strip()
        .str.lower()
        .map(FRAUD_MAP)
    )
    # Rows where mapping fails → NaN → drop (they're ambiguous)
    before = len(df)
    df = df.dropna(subset=['Fraud_Flag'])
    df['Fraud_Flag'] = df['Fraud_Flag'].astype(int)
    print(f"[label] {before - len(df):,} rows dropped (unmappable label); "
          f"{len(df):,} rows kept | fraud rate: {df['Fraud_Flag'].mean():.2%}")
    return df

# ── 3. Date features ──────────────────────────────────────────────────────────
def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ['Invoice_Date', 'Due_Date', 'Payment_Date']:
        df[col] = pd.to_datetime(df[col], errors='coerce')
    df['Invoice_Month']     = df['Invoice_Date'].dt.month.fillna(0).astype(int)
    df['Invoice_DayOfWeek'] = df['Invoice_Date'].dt.dayofweek.fillna(0).astype(int)
    df['Days_To_Due']       = (df['Due_Date'] - df['Invoice_Date']).dt.days.fillna(0)
    df['Late_Payment']      = (
        (df['Payment_Date'] > df['Due_Date']).astype(float).fillna(0).astype(int)
    )
    return df

# ── 4. Impute missing values ──────────────────────────────────────────────────
NUMERIC_COLS = [
    'Invoice_Amount', 'Tax_Amount', 'Total_Amount',
    'Processing_Days', 'Vendor_Reliability_Score',
    'Invoice_Frequency', 'Avg_Invoice_Amount', 'Deviation_From_Avg',
    'Days_To_Due', 'Late_Payment',
]
CAT_COLS = [
    'Vendor_ID', 'Payment_Status', 'Approved_By', 'Transaction_Type',
]

def impute(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in NUMERIC_COLS:
        if col in df.columns:
            # Convert to numeric first (handles object dtype edge cases)
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
    return df

# ── 5. Encode categoricals ────────────────────────────────────────────────────
def encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['Payment_Status_enc'] = df['Payment_Status'].map(
        {'Paid': 0, 'Pending': 1, 'Overdue': 2, 'Unknown': -1}
    ).fillna(-1).astype(int)

    df['Transaction_Type_enc'] = df['Transaction_Type'].map(
        {'Standard': 0, 'Urgent': 1, 'Recurring': 2,
         'One-Time': 3, 'Unknown': -1}
    ).fillna(-1).astype(int)

    return df

# ── 6. Feature list used by the model ────────────────────────────────────────
MODEL_FEATURES = [
    'Invoice_Amount', 'Tax_Amount', 'Total_Amount',
    'Processing_Days', 'Approval_Level',
    'Vendor_Reliability_Score', 'Invoice_Frequency',
    'Avg_Invoice_Amount', 'Deviation_From_Avg',
    'Invoice_Month', 'Invoice_DayOfWeek',
    'Days_To_Due', 'Late_Payment',
    'Payment_Status_enc', 'Transaction_Type_enc',
]

# ── 7. Full pipeline ──────────────────────────────────────────────────────────
def run_pipeline(raw_path=RAW_PATH, clean_path=CLEAN_PATH) -> pd.DataFrame:
    df = load_raw(raw_path)
    df = clean_fraud_flag(df)
    df = parse_dates(df)
    df = impute(df)
    df = encode(df)
    df.to_csv(clean_path, index=False)
    print(f"[done]  Clean dataset → {clean_path}  ({len(df):,} rows)")
    return df

if __name__ == '__main__':
    run_pipeline()
