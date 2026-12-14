"""Unit and integration tests for the Credit Card Fraud Detection API and SQLite logging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app import create_app


class TestFraudDetectionApp(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_predictions.db"
        self.app = create_app(db_path=self.db_path)
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_health_and_metrics_endpoints(self) -> None:
        health_res = self.client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        self.assertEqual(health_res.get_json()["status"], "ok")

        metrics_res = self.client.get("/api/metrics")
        self.assertEqual(metrics_res.status_code, 200)
        metrics = metrics_res.get_json()
        self.assertIn("random_forest", metrics["model_metrics"])
        self.assertIn("logistic_regression", metrics["model_metrics"])

    def test_predict_logs_to_sqlite(self) -> None:
        fraud_payload = {
            "transaction_amount": 1950.0,
            "avg_customer_amount": 60.0,
            "tx_frequency_1h": 7,
            "tx_frequency_24h": 11,
            "merchant_risk_score": 0.89,
            "distance_from_home_km": 420.0,
            "time_since_last_tx_min": 3.0,
            "is_international": 1,
            "is_online": 1,
            "hour_of_day": 2,
        }
        res = self.client.post("/api/predict", json=fraud_payload)
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["prediction"], 1)
        self.assertEqual(body["label"], "FRAUD")

        logs_res = self.client.get("/api/logs?limit=5")
        self.assertEqual(logs_res.status_code, 200)
        logs = logs_res.get_json()["logs"]
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["prediction"], 1)


if __name__ == "__main__":
    unittest.main()
