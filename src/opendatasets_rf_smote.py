import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _download_creditcardfraud_via_kagglehub() -> Path:
    """
    Download Kaggle dataset `mlg-ulb/creditcardfraud` via kagglehub.
    Returns a path to `creditcard.csv`.
    """
    import kagglehub  # type: ignore

    dataset_dir = Path(kagglehub.dataset_download("mlg-ulb/creditcardfraud"))
    csv_path = dataset_dir / "creditcard.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path} after kagglehub download.")
    return csv_path


def main() -> int:
    ap = argparse.ArgumentParser(description="ATM/Card-present fraud detection baseline (Kaggle + SMOTE + RF).")
    ap.add_argument(
        "--data-dir",
        default="data",
        help="Folder to save plots and optional copies (dataset itself is cached by kagglehub).",
    )
    ap.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Test split ratio (stratified).",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip saving PR-curve + confusion-matrix plots.",
    )
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    csv_path = _download_creditcardfraud_via_kagglehub()

    df = pd.read_csv(csv_path)
    if "Class" not in df.columns:
        raise ValueError("Expected a 'Class' column for fraud label.")

    scaler = StandardScaler()
    df["normAmount"] = scaler.fit_transform(df["Amount"].values.reshape(-1, 1))
    df = df.drop(["Time", "Amount"], axis=1)

    X = df.drop("Class", axis=1)
    y = df["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=y,
    )

    print(f"Original training shape: {X_train.shape}")
    print(f"Fraud cases in training: {int(y_train.sum())}")

    print("Applying SMOTE...")
    sm = SMOTE(random_state=args.seed)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    print(f"Resampled training shape: {X_train_res.shape}")
    print(f"Fraud cases after SMOTE: {int(np.sum(y_train_res))}")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=args.seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model.fit(X_train_res, y_train_res)

    y_probs = model.predict_proba(X_test)[:, 1]
    y_pred = (y_probs >= 0.5).astype(int)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    auprc = average_precision_score(y_test, y_probs)
    print(f"Area Under Precision-Recall Curve (AUPRC): {auprc:.4f}")

    if not args.no_plots:
        os.chdir(data_dir)
        precision, recall, _ = precision_recall_curve(y_test, y_probs)
        plt.figure(figsize=(10, 5))
        plt.step(recall, precision, where="post", color="b", alpha=0.7)
        plt.fill_between(recall, precision, step="post", alpha=0.3, color="b")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve (AUPRC = {auprc:.4f})")
        plt.tight_layout()
        plt.savefig("precision_recall_curve.png", dpi=160)
        plt.close()

        plt.figure(figsize=(6, 4))
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png", dpi=160)
        plt.close()

        print("Saved plots to data/precision_recall_curve.png and data/confusion_matrix.png")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

