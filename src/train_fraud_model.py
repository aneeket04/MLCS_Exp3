import argparse
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None


@dataclass(frozen=True)
class TrainResult:
    model_name: str
    pr_auc: float
    roc_auc: float
    recall_fraud: float
    precision_fraud: float


def _load_kaggle_creditcard_csv(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if "Class" not in df.columns:
        raise ValueError("Expected Kaggle credit card dataset with a 'Class' column.")
    y = df["Class"].astype(int)
    X = df.drop(columns=["Class"])
    return X, y


def _try_download_kaggle_dataset() -> str | None:
    """
    Downloads Kaggle dataset `mlg-ulb/creditcardfraud` using kagglehub.
    Returns the path to `creditcard.csv` if found.
    """
    try:
        import kagglehub  # type: ignore
    except Exception:
        return None

    try:
        dataset_dir = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
    except Exception:
        return None

    candidate = os.path.join(dataset_dir, "creditcard.csv")
    return candidate if os.path.exists(candidate) else None


def _make_synthetic_atm_like(n_samples: int, fraud_rate: float, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    # Simple fallback to let the pipeline run without the Kaggle CSV present.
    weights = [1.0 - fraud_rate, fraud_rate]
    X, y = make_classification(
        n_samples=n_samples,
        n_features=30,
        n_informative=10,
        n_redundant=10,
        n_repeated=0,
        n_clusters_per_class=2,
        weights=weights,
        flip_y=0.001,
        class_sep=1.0,
        random_state=seed,
    )
    cols = [f"f{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=cols), pd.Series(y, name="Class")


def _build_preprocess(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = list(X.columns)
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer([("num", numeric, num_cols)], remainder="drop")


def _train_and_eval(
    name: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
) -> tuple[TrainResult, Pipeline]:
    preprocess = _build_preprocess(X_train)

    # Apply SMOTE after preprocessing (on numeric, scaled space).
    # We do it manually to keep the script simple and explicit.
    X_train_p = preprocess.fit_transform(X_train)
    X_test_p = preprocess.transform(X_test)

    smote = SMOTE(random_state=seed)
    X_res, y_res = smote.fit_resample(X_train_p, y_train)

    model.fit(X_res, y_res)
    proba = model.predict_proba(X_test_p)[:, 1]
    pred = (proba >= 0.5).astype(int)

    pr_auc = float(average_precision_score(y_test, proba))
    roc_auc = float(roc_auc_score(y_test, proba))
    precision, recall, _, _ = precision_recall_fscore_support(y_test, pred, average=None, labels=[0, 1])

    result = TrainResult(
        model_name=name,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        recall_fraud=float(recall[1]),
        precision_fraud=float(precision[1]),
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", model),
        ]
    )

    print(f"\n=== {name} ===")
    print(f"PR-AUC:  {pr_auc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(classification_report(y_test, pred, digits=4))

    return result, pipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a simple fraud detection model with SMOTE.")
    ap.add_argument("--data", default="data/creditcard.csv", help="Path to CSV (Kaggle creditcard.csv expected).")
    ap.add_argument("--artifacts", default="artifacts", help="Folder to save trained model artifacts.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--synthetic-samples", type=int, default=40000)
    ap.add_argument("--synthetic-fraud-rate", type=float, default=0.005)
    ap.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic fallback if Kaggle download fails.")
    args = ap.parse_args()

    if os.path.exists(args.data):
        print(f"Loading dataset from {args.data}")
        X, y = _load_kaggle_creditcard_csv(args.data)
    else:
        downloaded = _try_download_kaggle_dataset()
        if downloaded is not None:
            print(f"Downloaded Kaggle dataset. Loading {downloaded}")
            X, y = _load_kaggle_creditcard_csv(downloaded)
        elif args.allow_synthetic:
            print(
                f"Dataset not found at {args.data} and Kaggle download failed. "
                "Running with a synthetic imbalanced dataset instead."
            )
            X, y = _make_synthetic_atm_like(args.synthetic_samples, args.synthetic_fraud_rate, args.seed)
        else:
            raise FileNotFoundError(
                f"Dataset not found at {args.data} and Kaggle auto-download failed.\n"
                "Fix options:\n"
                "1) Place Kaggle `creditcard.csv` at data/creditcard.csv\n"
                "2) Configure Kaggle credentials for kagglehub and re-run\n"
                "   - Sign in to Kaggle, create an API token, then set:\n"
                "     KAGGLE_USERNAME and KAGGLE_KEY (or kaggle.json)\n"
                "3) As a fallback, run with synthetic data by passing --allow-synthetic\n"
            )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    candidates: list[tuple[str, object]] = []
    candidates.append(
        (
            "RandomForest",
            RandomForestClassifier(
                n_estimators=300,
                random_state=args.seed,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        )
    )

    if XGBClassifier is not None:
        candidates.append(
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=500,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    reg_lambda=1.0,
                    random_state=args.seed,
                    n_jobs=-1,
                    eval_metric="logloss",
                ),
            )
        )

    results: list[TrainResult] = []
    best: tuple[TrainResult, Pipeline] | None = None

    for name, model in candidates:
        r, p = _train_and_eval(name, model, X_train, y_train, X_test, y_test, args.seed)
        results.append(r)
        if best is None or r.pr_auc > best[0].pr_auc:
            best = (r, p)

    assert best is not None
    os.makedirs(args.artifacts, exist_ok=True)
    out_path = os.path.join(args.artifacts, "best_model.joblib")
    joblib.dump(best[1], out_path)

    print("\n=== Best model (by PR-AUC) ===")
    print(best[0])
    print(f"Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

