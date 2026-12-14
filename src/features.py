"""Shared feature engineering for credit card transaction fraud detection."""

from __future__ import annotations

import numpy as np
import pandas as pd


RAW_FEATURE_COLUMNS = [
    "transaction_amount",
    "avg_customer_amount",
    "tx_frequency_1h",
    "tx_frequency_24h",
    "merchant_risk_score",
    "distance_from_home_km",
    "time_since_last_tx_min",
    "is_international",
    "is_online",
    "hour_of_day",
]

ENGINEERED_FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + [
    "amount_to_avg_ratio",
    "log_transaction_amount",
    "velocity_spike_ratio",
    "intl_high_risk_interaction",
    "night_transaction_flag",
]


def engineer_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute domain-specific fraud features from raw transaction attributes."""
    out = df.copy()
    avg_amt = np.maximum(out["avg_customer_amount"].astype(float), 1.0)
    tx_amt = np.maximum(out["transaction_amount"].astype(float), 0.01)
    freq_1h = np.maximum(out["tx_frequency_1h"].astype(float), 0.0)
    freq_24h = np.maximum(out["tx_frequency_24h"].astype(float), 1.0)

    out["amount_to_avg_ratio"] = np.round(tx_amt / avg_amt, 4)
    out["log_transaction_amount"] = np.round(np.log1p(tx_amt), 4)
    out["velocity_spike_ratio"] = np.round(freq_1h / freq_24h, 4)
    out["intl_high_risk_interaction"] = np.round(
        out["is_international"].astype(float) * out["merchant_risk_score"].astype(float), 4
    )
    out["night_transaction_flag"] = ((out["hour_of_day"].astype(int) < 5) | (out["hour_of_day"].astype(int) >= 23)).astype(int)

    return out[ENGINEERED_FEATURE_COLUMNS]
