"""Flask REST API backend with SQLite prediction logging and web frontend."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.features import RAW_FEATURE_COLUMNS, engineer_transaction_features
from src.train_model import train_and_save


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "predictions.db"


def init_db(db_path: Path) -> None:
    """Create the SQLite predictions log table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                transaction_amount REAL NOT NULL,
                avg_customer_amount REAL NOT NULL,
                tx_frequency_1h INTEGER NOT NULL,
                tx_frequency_24h INTEGER NOT NULL,
                merchant_risk_score REAL NOT NULL,
                distance_from_home_km REAL NOT NULL,
                time_since_last_tx_min REAL NOT NULL,
                is_international INTEGER NOT NULL,
                is_online INTEGER NOT NULL,
                hour_of_day INTEGER NOT NULL,
                fraud_probability REAL NOT NULL,
                prediction INTEGER NOT NULL,
                risk_level TEXT NOT NULL
            )
            """
        )
        conn.commit()


def ensure_model_ready() -> tuple[Any, dict[str, Any]]:
    """Load persisted model and metrics, training them if missing."""
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        train_and_save(PROJECT_ROOT)
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, metrics


def classify_risk(probability: float) -> str:
    """Convert fraud probability into an operational risk tier."""
    if probability >= 0.75:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"


def create_app(db_path: Path | None = None) -> Flask:
    """Application factory for the Credit Card Fraud Detection web app."""
    app = Flask(__name__)
    resolved_db = db_path or DEFAULT_DB_PATH
    init_db(resolved_db)
    model, metrics = ensure_model_ready()

    @app.get("/")
    def index() -> str:
        return render_template("index.html", metrics=metrics)

    @app.get("/api/health")
    def health() -> Any:
        return jsonify(
            {
                "status": "ok",
                "selected_model": metrics["selected_model"],
                "database": str(resolved_db.name),
            }
        )

    @app.get("/api/metrics")
    def get_metrics() -> Any:
        return jsonify(metrics)

    @app.post("/api/predict")
    def predict() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be valid JSON."}), 400

        missing = [field for field in RAW_FEATURE_COLUMNS if field not in payload]
        if missing:
            return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

        try:
            row = {
                "transaction_amount": float(payload["transaction_amount"]),
                "avg_customer_amount": float(payload["avg_customer_amount"]),
                "tx_frequency_1h": int(payload["tx_frequency_1h"]),
                "tx_frequency_24h": int(payload["tx_frequency_24h"]),
                "merchant_risk_score": float(payload["merchant_risk_score"]),
                "distance_from_home_km": float(payload["distance_from_home_km"]),
                "time_since_last_tx_min": float(payload["time_since_last_tx_min"]),
                "is_international": int(bool(payload["is_international"])),
                "is_online": int(bool(payload["is_online"])),
                "hour_of_day": int(payload["hour_of_day"]),
            }
        except (TypeError, ValueError) as exc:
            return jsonify({"error": f"Invalid numeric field value: {exc}"}), 400

        features_df = engineer_transaction_features(pd.DataFrame([row]))
        fraud_prob = float(model.predict_proba(features_df)[0][1])
        is_fraud = int(fraud_prob >= 0.5)
        risk_level = classify_risk(fraud_prob)
        created_at = datetime.now(timezone.utc).isoformat()

        with closing(sqlite3.connect(resolved_db)) as conn, conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_logs (
                    created_at, transaction_amount, avg_customer_amount,
                    tx_frequency_1h, tx_frequency_24h, merchant_risk_score,
                    distance_from_home_km, time_since_last_tx_min,
                    is_international, is_online, hour_of_day,
                    fraud_probability, prediction, risk_level
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    row["transaction_amount"],
                    row["avg_customer_amount"],
                    row["tx_frequency_1h"],
                    row["tx_frequency_24h"],
                    row["merchant_risk_score"],
                    row["distance_from_home_km"],
                    row["time_since_last_tx_min"],
                    row["is_international"],
                    row["is_online"],
                    row["hour_of_day"],
                    round(fraud_prob, 4),
                    is_fraud,
                    risk_level,
                ),
            )
            log_id = cursor.lastrowid
            conn.commit()

        return jsonify(
            {
                "log_id": log_id,
                "created_at": created_at,
                "prediction": is_fraud,
                "label": "FRAUD" if is_fraud == 1 else "LEGITIMATE",
                "fraud_probability": round(fraud_prob, 4),
                "risk_level": risk_level,
                "model_used": metrics["selected_model"],
            }
        )

    @app.get("/api/logs")
    def get_logs() -> Any:
        limit = min(max(request.args.get("limit", default=20, type=int), 1), 100)
        with closing(sqlite3.connect(resolved_db)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM prediction_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return jsonify({"logs": [dict(r) for r in rows]})

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=5000, debug=False)
