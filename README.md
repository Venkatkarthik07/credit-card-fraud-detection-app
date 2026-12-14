# Credit Card Fraud Detection Web Application

A real-time machine learning web application for detecting anomalous and fraudulent credit card transactions, built with **Python**, **Scikit-Learn**, **Flask**, **HTML/CSS/JavaScript**, **SQLite**, and validated with **Postman**.

## Overview
- **Feature Engineering & EDA**: Derives transaction velocity spikes (`velocity_spike_ratio`), amount anomaly ratios (`amount_to_avg_ratio`), log-scaled transaction amount, international high-risk merchant interaction, and late-night indicators.
- **Imbalanced Fraud Modeling**: Handles ~3% fraud class imbalance using stratified train/test splitting, minority-class upsampling, and `class_weight="balanced"`.
- **Model Comparison**: Trains and evaluates **Random Forest** and **Logistic Regression** on **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**, automatically serving the top model.
- **Full-Stack Integration**: Flask REST API (`/api/predict`, `/api/metrics`, `/api/logs`, `/api/health`) paired with an interactive HTML/CSS/JS frontend, SQLite prediction audit log, and a ready-to-import Postman collection.

## Tech Stack
- **Machine Learning & Data**: Python, Scikit-Learn, Pandas, NumPy, Joblib
- **Backend & Database**: Flask REST API, SQLite
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **API Testing**: Postman (`postman/Credit_Card_Fraud_Detection.postman_collection.json`)

## Project Structure
```text
credit-card-fraud-detection-app/
├── data/                       # Synthetic imbalanced transactions dataset
├── database/                   # SQLite prediction log database (auto-created)
├── models/                     # Trained model artifact & evaluation metrics JSON
├── postman/                    # Postman collection for REST API validation
├── src/
│   ├── features.py             # Feature engineering pipeline
│   ├── generate_dataset.py     # Imbalanced transaction generator
│   └── train_model.py          # EDA, upsampling, Random Forest & Logistic Regression training
├── static/
│   ├── app.js                  # Frontend scoring & live log viewer
│   └── styles.css              # Dark dashboard theme
├── templates/
│   └── index.html              # Web UI
├── tests/
│   └── test_app.py             # API & SQLite integration tests
├── app.py                      # Flask application & REST endpoints
└── requirements.txt
```

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate dataset and train models**
   ```bash
   python -m src.generate_dataset
   python -m src.train_model
   ```

3. **Run tests**
   ```bash
   python -m unittest discover -s tests -v
   ```

4. **Start the Flask web app**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser, or import `postman/Credit_Card_Fraud_Detection.postman_collection.json` into Postman.
