import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from matplotlib import pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def _download_creditcardfraud_via_kagglehub() -> Path:
    import kagglehub  # type: ignore

    dataset_dir = Path(kagglehub.dataset_download("mlg-ulb/creditcardfraud"))
    csv_path = dataset_dir / "creditcard.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path} after kagglehub download.")
    return csv_path


def main() -> int:
    ap = argparse.ArgumentParser(description="XGBoost + simple feature engineering (Kaggle creditcardfraud).")
    ap.add_argument("--test-size", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--plots-dir", default="data", help="Where to save plots.")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--n-estimators", type=int, default=50)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--learning-rate", type=float, default=0.1)
    args = ap.parse_args()

    csv_path = _download_creditcardfraud_via_kagglehub()
    df_raw = pd.read_csv(csv_path)

    scaler = StandardScaler()
    df_raw["normAmount"] = scaler.fit_transform(df_raw["Amount"].values.reshape(-1, 1))
    df_raw["Hour"] = (df_raw["Time"] // 3600) % 24

    df_raw["Is_High_Value"] = (df_raw["Amount"] > 1000).astype(int)
    df_raw["Is_Whole_Number"] = (df_raw["Amount"] % 1 == 0).astype(int)
    df_raw["hour_sin"] = np.sin(2 * np.pi * df_raw["Hour"] / 24)
    df_raw["hour_cos"] = np.cos(2 * np.pi * df_raw["Hour"] / 24)

    X = df_raw.drop(["Time", "Amount", "Hour", "Class"], axis=1)
    y = df_raw["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    sm = SMOTE(random_state=args.seed)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    print("Training Final Model...")
    final_model = XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        eval_metric="logloss",
        random_state=args.seed,
        n_jobs=-1,
    )
    final_model.fit(X_train_res, y_train_res)

    y_pred = final_model.predict(X_test)
    y_probs = final_model.predict_proba(X_test)[:, 1]
    auprc = average_precision_score(y_test, y_probs)

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, digits=4))
    print(f"Area Under Precision-Recall Curve (AUPRC): {auprc:.4f}")

    if not args.no_plots:
        plots_dir = Path(args.plots_dir)
        plots_dir.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(14, 5))

        plt.subplot(1, 2, 1)
        sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
        plt.title("Final Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        plt.subplot(1, 2, 2)
        precision, recall, _ = precision_recall_curve(y_test, y_probs)
        plt.step(recall, precision, color="b", alpha=0.7, where="post")
        plt.fill_between(recall, precision, alpha=0.3, color="b")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve (AUPRC = {auprc:.4f})")

        plt.tight_layout()
        out_path = plots_dir / "xgb_confusion_pr.png"
        plt.savefig(out_path, dpi=160)
        plt.close()
        print(f"Saved plot: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

