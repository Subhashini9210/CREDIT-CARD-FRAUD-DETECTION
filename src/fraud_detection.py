"""Train and evaluate credit card fraud detection models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier


RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/creditcard.csv"),
        help="Path to creditcard.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models"),
        help="Directory for models and evaluation plots",
    )
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place creditcard.csv in dataset/ or pass --data /path/to/creditcard.csv."
        )

    data = pd.read_csv(path)
    required = {"Class"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if "Time" not in data.columns or "Amount" not in data.columns:
        raise ValueError("Dataset must contain Time and Amount columns")
    if data["Class"].nunique() != 2:
        raise ValueError("The Class column must contain both 0 and 1")
    if data.isna().any().any():
        raise ValueError("Dataset contains missing values")
    return data


def build_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            scale_pos_weight=1,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def plot_confusion_matrix(model_name: str, y_true: pd.Series, y_pred: np.ndarray, output: Path) -> None:
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close()


def plot_precision_recall(
    model_name: str, y_true: pd.Series, y_score: np.ndarray, output: Path
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{model_name} - Precision-Recall Curve")
    plt.tight_layout()
    plt.savefig(output / f"{model_name}_precision_recall.png", dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    data = load_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)

    X = data.drop(columns=["Class"])
    y = data["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    scaler = RobustScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
    X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"Training rows: {len(X_train_resampled)}")

    results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, object] = {}

    for model_name, model in build_models().items():
        model.fit(X_train_resampled, y_train_resampled)
        y_score = model.predict_proba(X_test)[:, 1]
        y_pred = (y_score >= 0.5).astype(int)

        report = classification_report(
            y_test, y_pred, target_names=["Legitimate", "Fraud"], output_dict=True
        )
        results[model_name] = {
            "precision": report["Fraud"]["precision"],
            "recall": report["Fraud"]["recall"],
            "f1": report["Fraud"]["f1-score"],
            "roc_auc": roc_auc_score(y_test, y_score),
            "average_precision": average_precision_score(y_test, y_score),
        }
        fitted_models[model_name] = model

        plot_confusion_matrix(model_name, y_test, y_pred, args.output)
        plot_precision_recall(model_name, y_test, y_score, args.output)
        print(f"\n{model_name}")
        print(classification_report(y_test, y_pred, target_names=["Legitimate", "Fraud"]))

    best_name = max(results, key=lambda name: results[name]["average_precision"])
    best_model = fitted_models[best_name]
    joblib.dump(best_model, args.output / "fraud_model.pkl")
    joblib.dump(scaler, args.output / "amount_time_scaler.pkl")

    with (args.output / "model_results.json").open("w", encoding="utf-8") as file:
        json.dump({"best_model": best_name, "models": results}, file, indent=2)

    print(f"\nBest model by average precision: {best_name}")
    print(json.dumps(results, indent=2))
    print(f"Saved model and reports to: {args.output}")


if __name__ == "__main__":
    main()
