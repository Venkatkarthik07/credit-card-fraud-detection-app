"""Generate an imbalanced credit card transactions dataset for EDA and fraud modeling."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_transactions_dataset(n_rows: int = 8000, fraud_rate: float = 0.03, seed: int = 42) -> pd.DataFrame:
    """Simulate realistic legitimate and fraudulent credit card transactions."""
    rng = np.random.default_rng(seed)
    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud

    # Legitimate transactions (include borderline travel/high-spend cases for realism)
    legit_avg = rng.lognormal(mean=4.0, sigma=0.55, size=n_legit)
    legit_amt = np.clip(legit_avg * rng.lognormal(mean=0.1, sigma=0.65, size=n_legit), 2.0, 4500.0)
    legit = pd.DataFrame(
        {
            "transaction_amount": np.round(legit_amt, 2),
            "avg_customer_amount": np.round(legit_avg, 2),
            "tx_frequency_1h": rng.poisson(1.1, size=n_legit),
            "tx_frequency_24h": rng.integers(1, 12, size=n_legit),
            "merchant_risk_score": np.round(rng.beta(1.8, 4.5, size=n_legit), 3),
            "distance_from_home_km": np.round(rng.exponential(28.0, size=n_legit), 2),
            "time_since_last_tx_min": np.round(rng.exponential(180.0, size=n_legit), 1),
            "is_international": rng.binomial(1, 0.14, size=n_legit),
            "is_online": rng.binomial(1, 0.48, size=n_legit),
            "hour_of_day": rng.integers(0, 24, size=n_legit),
            "is_fraud": 0,
        }
    )

    # Fraudulent transactions (mix of obvious velocity/amount spikes and stealthy moderate anomalies)
    fraud_avg = rng.lognormal(mean=3.9, sigma=0.55, size=n_fraud)
    fraud_amt = np.clip(fraud_avg * rng.uniform(1.4, 9.0, size=n_fraud), 25.0, 9500.0)
    fraud = pd.DataFrame(
        {
            "transaction_amount": np.round(fraud_amt, 2),
            "avg_customer_amount": np.round(fraud_avg, 2),
            "tx_frequency_1h": rng.integers(2, 10, size=n_fraud),
            "tx_frequency_24h": rng.integers(3, 16, size=n_fraud),
            "merchant_risk_score": np.round(rng.beta(3.6, 2.2, size=n_fraud), 3),
            "distance_from_home_km": np.round(rng.exponential(130.0, size=n_fraud) + 8.0, 2),
            "time_since_last_tx_min": np.round(rng.exponential(35.0, size=n_fraud), 1),
            "is_international": rng.binomial(1, 0.58, size=n_fraud),
            "is_online": rng.binomial(1, 0.80, size=n_fraud),
            "hour_of_day": rng.choice([0, 1, 2, 3, 4, 23, 11, 15, 19, 21], size=n_fraud),
            "is_fraud": 1,
        }
    )

    combined = pd.concat([legit, fraud], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "transactions.csv"
    df = generate_transactions_dataset()
    df.to_csv(out_path, index=False)
    fraud_pct = round(df["is_fraud"].mean() * 100, 2)
    print(f"Generated {len(df)} transactions ({fraud_pct}% fraud) -> {out_path}")


if __name__ == "__main__":
    main()
