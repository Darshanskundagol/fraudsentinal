# Fraud Detection Project

This project is ready to run from the current workspace using the included virtual environment and application files.

## Quick start

1. Open the workspace folder in VS Code: `c:\Users\darsh\Downloads\fraude detection file`
2. Activate the virtual environment:
   - PowerShell: `& ".\.venv\Scripts\Activate.ps1`
3. Install dependencies if needed:
   - `python -m pip install -r requirements.txt`
4. Launch the app with one click:
   - `run_dashboard.bat`
   - or use VS Code task: `Terminal → Run Task... → Run Fraud Detection Dashboard`
5. Open the browser if it does not open automatically:
   - `frade detection\index.html` or `http://127.0.0.1:5000`

## Project layout

- `frade detection\app.py` — Flask REST API server
- `frade detection\data_cleaning.py` — data cleaning pipeline
- `frade detection\model_training.py` — model training script
- `frade detection\predict.py` — prediction module
- `frade detection\requirements.txt` — Python dependency list
- `data\fraud_clean.csv` — cleaned dataset used by the app
- `models\` — trained model artifacts and metrics

## Run details

- API URL: `http://127.0.0.1:5000`
- Launches from the root folder and uses `.venv` at the workspace root
- The server will load the cleaned dataset and model artifacts automatically
- The Flask server now binds to `0.0.0.0`, so it can be opened from other devices on the same network

## Mobile access

To use the dashboard from a mobile browser on the same Wi-Fi network:
1. Start the app with `run_dashboard.bat` or the VS Code task.
2. Find the host machine IP address (for example `192.168.1.100`).
3. Open `http://<host-ip>:5000` in the mobile browser.

## Notes

- If `data\fraud_dirty.csv` is missing, the pipeline cannot regenerate `data\fraud_clean.csv`.
- Existing model artifacts are present in `models\` so `app.py` should start without retraining.
