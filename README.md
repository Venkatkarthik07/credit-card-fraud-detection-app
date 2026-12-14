# Credit Card Fraud Detection Web Application

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-Logging-003B57?logo=sqlite&logoColor=white)

A full-stack machine learning web application for real-time credit card fraud scoring. It pairs a Flask REST API and SQLite prediction log with an HTML/CSS/JavaScript frontend, and includes a Postman collection for endpoint testing.

## What It Does
1. **Feature Engineering (`src/features.py`)**: Derives `amount_to_avg_ratio`, `log_transaction_amount`, `velocity_spike_ratio`, `intl_high_risk_interaction`, and `night_transaction_flag` from transaction amount, frequency, distance, and merchant risk inputs.
2. **Imbalanced Classification (`src/train_model.py`)**: Handles class imbalance (`3.0%` fraud across `8,000` transactions) using stratified splitting, minority-class upsampling on the training set, and `class_weight="balanced"`.
3. **Model Comparison**: Trains both **Logistic Regression** and **Random Forest**, evaluates Precision, Recall, F1, and ROC-AUC, and saves the highest-scoring pipeline.
4. **REST API & Audit Logging (`app.py`)**: Serves `/api/predict`, `/api/metrics`, `/api/logs`, and `/api/health`, persisting every prediction to SQLite (`database/predictions.db`).

## Model Evaluation (Stratified Test Split)

| Model | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8000 | 1.0000 | 0.8889 | 0.9999 |
| Random Forest | 0.8462 | 0.9167 | 0.8800 | 0.9991 |

## API Endpoints (Postman Ready)
Import `postman/Credit_Card_Fraud_Detection.postman_collection.json` into Postman, or call the endpoints directly:
- `GET /api/health` — service status and active model name
- `GET /api/metrics` — EDA summary and test metrics for both models
- `POST /api/predict` — scores a JSON transaction payload, assigns risk tier (`LOW` / `MEDIUM` / `HIGH`), and logs the result to SQLite
- `GET /api/logs?limit=20` — retrieves recent prediction logs

## Setup & Usage
```bash
pip install -r requirements.txt
python -m src.generate_dataset
python -m src.train_model
python -m unittest discover -s tests -v
python app.py
```
Then visit `http://127.0.0.1:5000` to test legitimate and fraudulent transaction presets in the UI.

## Author
**Kasamsetty Venkata Karthik** — [GitHub](https://github.com/Venkatkarthik07) · venkatakarthik.6304@gmail.com
