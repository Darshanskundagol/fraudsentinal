# 🔍 FraudSentinel — Invoice Fraud Detection System
**AI/ML Project | Dyashin Technosoft | ERP Finance Automation**

---

## Project Structure

```
fraud_detection/
├── data/
│   ├── fraud_dirty.csv          ← Original messy dataset (10,000 rows)
│   └── fraud_clean.csv          ← Auto-generated after first run
├── src/
│   ├── data_cleaning.py         ← Data pipeline (impute, encode, engineer)
│   ├── model_training.py        ← Train RF + IsolationForest models
│   └── predict.py               ← Inference module (single + batch)
├── models/
│   ├── rf_model.pkl             ← Trained Random Forest
│   ├── iso_model.pkl            ← Trained Isolation Forest
│   ├── scaler.pkl               ← StandardScaler
│   ├── metrics.json             ← Evaluation metrics
│   └── feature_importance.csv   ← Feature rankings
├── frontend/
│   └── index.html               ← Full React-style dashboard (single file)
├── app.py                       ← Flask REST API
├── requirements.txt
└── README.md
```

---

## Step-by-Step Build Guide

### Step 1 — VS Code Setup
```
1. Open VS Code
2. Open folder: File → Open Folder → select fraud_detection/
3. Install the Python extension (ms-python.python)
4. Select Python interpreter: Ctrl+Shift+P → "Python: Select Interpreter"
```

### Step 2 — Install Dependencies
```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### Step 3 — Prepare the Dataset
Place your raw CSV at `data/fraud_dirty.csv`, then run:
```bash
python src/data_cleaning.py
```
This will:
- Standardise 21 different Fraud_Flag variants → binary 0/1
- Impute missing values (median for numeric, 'Unknown' for categorical)
- Engineer date features (month, day-of-week, days-to-due, late payment)
- Encode categorical variables
- Save `data/fraud_clean.csv`

### Step 4 — Train the Models
```bash
python src/model_training.py
```
This trains:
- **RandomForestClassifier** (200 trees, balanced class weights)
- **IsolationForest** (unsupervised anomaly detection)
- Saves all `.pkl` files to `models/`
- Prints ROC-AUC, F1, Accuracy, Confusion Matrix

### Step 5 — Start the API Server
```bash
python app.py
```
Server runs at `http://127.0.0.1:5000`

Available endpoints:
| Endpoint | Method | Description |
|---|---|---|
| `/api/stats` | GET | Dashboard KPIs |
| `/api/transactions` | GET | Paginated transaction list |
| `/api/predict` | POST | Single invoice prediction |
| `/api/feature_importance` | GET | Top features |
| `/api/risk_distribution` | GET | Risk breakdown |
| `/api/monthly_trend` | GET | Time-series data |

### Step 6 — Open the Dashboard
Open `frontend/index.html` in your browser.

For full API connectivity, use VS Code's Live Server extension:
1. Install "Live Server" extension in VS Code
2. Right-click `frontend/index.html` → "Open with Live Server"

---

## ML Models Explained

### Random Forest Classifier
- Supervised learning (uses labelled Fraud_Flag)
- 200 decision trees vote on each invoice
- `class_weight='balanced'` handles class imbalance
- Outputs fraud probability (0–1)

### Isolation Forest  
- Unsupervised anomaly detection
- No labels needed — detects unusual patterns
- Contamination set to 12% (estimated fraud rate)
- Flags invoices that are statistically anomalous

### Features Used (15 total)
```
Invoice_Amount, Tax_Amount, Total_Amount,
Processing_Days, Approval_Level,
Vendor_Reliability_Score, Invoice_Frequency,
Avg_Invoice_Amount, Deviation_From_Avg,
Invoice_Month, Invoice_DayOfWeek,
Days_To_Due, Late_Payment,
Payment_Status_enc, Transaction_Type_enc
```

---

## Risk Labels
| Label | Fraud Probability | Action |
|---|---|---|
| 🚨 High | ≥ 65% | Immediate review required |
| ⚠️ Medium | 35–64% | Flag for audit |
| ✅ Low | < 35% | Clear to process |

---

## Testing a Single Prediction
```python
from src.predict import predict_invoice

result = predict_invoice({
    "Invoice_Amount": 85000,
    "Tax_Amount": 8500,
    "Total_Amount": 93500,
    "Processing_Days": 1,
    "Approval_Level": 1,
    "Vendor_Reliability_Score": 2.5,
    "Invoice_Frequency": 15,
    "Avg_Invoice_Amount": 12000,
    "Deviation_From_Avg": 73000,
    "Payment_Status_enc": 1,
    "Transaction_Type_enc": 1,
    "Invoice_Month": 12,
    "Invoice_DayOfWeek": 4,
    "Days_To_Due": 3,
    "Late_Payment": 1,
})
print(result)
# {'fraud_probability': 0.87, 'risk_label': 'High', 'anomaly_score': -0.32, 'is_anomaly': True}
```

---

## Deliverables Checklist
- [x] Clean + enriched dataset (`data/fraud_clean.csv`)
- [x] Data cleaning pipeline (`src/data_cleaning.py`)
- [x] ML model training (`src/model_training.py`)
- [x] Inference module (`src/predict.py`)
- [x] REST API (`app.py`)
- [x] Interactive frontend dashboard (`frontend/index.html`)
- [x] Model evaluation metrics (`models/metrics.json`)
- [x] Feature importance report (`models/feature_importance.csv`)
