"""EDA, class-imbalance handling, model training, and evaluation (Random Forest vs Logistic Regression)."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from src.features import ENGINEERED_FEATURE_COLUMNS, engineer_transaction_features


def upsample_minority_class(X_train: pd.DataFrame, y_train: pd.Series, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Handle severe fraud class imbalance by upsampling minority fraud records in the training split."""
    train_df = X_train.copy()
    train_df["is_fraud"] = y_train.values

    majority = train_df[train_df["is_fraud"] == 0]
    minority = train_df[train_df["is_fraud"] == 1]

    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=max(len(minority), int(len(majority) * 0.25)),
        random_state=seed,
    )
    balanced = pd.concat([majority, minority_upsampled], ignore_index=True).sample(frac=1.0, random_state=seed)
    return balanced[ENGINEERED_FEATURE_COLUMNS], balanced["is_fraud"]


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    """Compute Precision, Recall, F1, and ROC-AUC on imbalanced test data."""
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }


def train_and_save(project_root: Path | None = None) -> dict[str, object]:
    """Run EDA, train Logistic Regression and Random Forest, and persist the best model."""
    root = project_root or Path(__file__).resolve().parents[1]
    data_path = root / "data" / "transactions.csv"
    if not data_path.exists():
        from src.generate_dataset import generate_transactions_dataset

        data_path.parent.mkdir(parents=True, exist_ok=True)
        generate_transactions_dataset().to_csv(data_path, index=False)

    raw_df = pd.read_csv(data_path)
    X = engineer_transaction_features(raw_df)
    y = raw_df["is_fraud"].astype(int)

    eda_summary = {
        "total_transactions": int(len(raw_df)),
        "fraud_transactions": int(y.sum()),
        "fraud_rate_pct": round(float(y.mean() * 100), 2),
        "avg_amount_legit": round(float(raw_df.loc[y == 0, "transaction_amount"].mean()), 2),
        "avg_amount_fraud": round(float(raw_df.loc[y == 1, "transaction_amount"].mean()), 2),
        "avg_merchant_risk_legit": round(float(raw_df.loc[y == 0, "merchant_risk_score"].mean()), 3),
        "avg_merchant_risk_fraud": round(float(raw_df.loc[y == 1, "merchant_risk_score"].mean()), 3),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train_bal, y_train_bal = upsample_minority_class(X_train, y_train, seed=42)

    candidates = {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=10,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                )
            ]
        ),
    }

    results: dict[str, dict[str, float]] = {}
    for name, pipeline in candidates.items():
        pipeline.fit(X_train_bal, y_train_bal)
        results[name] = evaluate_model(pipeline, X_test, y_test)

    best_name = max(results, key=lambda k: (results[k]["roc_auc"], results[k]["f1_score"]))
    best_model = candidates[best_name]

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, models_dir / "fraud_model.joblib")

    report = {
        "selected_model": best_name,
        "eda_summary": eda_summary,
        "model_metrics": results,
        "features": ENGINEERED_FEATURE_COLUMNS,
    }
    (models_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = train_and_save()
    print(f"Selected model: {report['selected_model']}")
    print("Model metrics:", json.dumps(report["model_metrics"], indent=2))


if __name__ == "__main__":
    main()
