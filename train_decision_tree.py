import argparse
import json
import os
from pathlib import Path
from typing import Tuple, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
)
CSV_WITHIN_ZIP = "bank-additional/bank-additional-full.csv"


def ensure_dirs() -> Tuple[Path, Path, Path]:
    root = Path(__file__).parent
    data_dir = root / "data"
    artifacts_dir = root / "artifacts"
    plots_dir = artifacts_dir / "plots"
    data_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, artifacts_dir, plots_dir


def load_bank_marketing(data_dir: Path) -> pd.DataFrame:
    local_zip = data_dir / "bank-additional.zip"
    local_csv = data_dir / "bank-additional-full.csv"

    if local_csv.exists():
        df = pd.read_csv(local_csv, sep=";")
        return df

    # Download and extract only once; pandas can read compressed but we want a stable local copy
    try:
        # Pandas can read from zip with a file path pattern
        df = pd.read_csv(UCI_URL, compression="zip", sep=";", storage_options=None)
        # If the above ever fails (some pandas versions), fallback to manual approach
        df.to_csv(local_csv, index=False, sep=";")
        return df
    except Exception:
        import io
        import zipfile
        import urllib.request

        with urllib.request.urlopen(UCI_URL) as resp:
            content = resp.read()
            with open(local_zip, "wb") as f:
                f.write(content)
        with zipfile.ZipFile(local_zip, "r") as zf:
            with zf.open(CSV_WITHIN_ZIP) as f:
                df = pd.read_csv(f, sep=";")
        df.to_csv(local_csv, index=False, sep=";")
        return df


def infer_feature_types(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
    categorical = [
        c for c in df.columns if df[c].dtype == "object" and c != target_col
    ]
    numerical = [
        c for c in df.columns if c != target_col and df[c].dtype != "object"
    ]
    return numerical, categorical


def build_pipeline(numerical: List[str], categorical: List[str], random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="passthrough",
    )

    clf = DecisionTreeClassifier(random_state=random_state)
    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
    return pipe


def train_and_evaluate(
    df: pd.DataFrame,
    artifacts_dir: Path,
    plots_dir: Path,
    test_size: float,
    random_state: int,
    grid_search: bool,
) -> None:
    target_col = "y"

    # Standardize column names
    df.columns = [c.strip() for c in df.columns]
    # Clean target
    if set(df[target_col].unique()) == {"yes", "no"} or set(df[target_col].unique()) == {"no", "yes"}:
        y = df[target_col].map({"no": 0, "yes": 1}).astype(int)
    else:
        # Fallback: treat non-"yes" as 0
        y = (df[target_col].astype(str).str.lower() == "yes").astype(int)

    X = df.drop(columns=[target_col])
    numerical, categorical = infer_feature_types(df, target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipe = build_pipeline(numerical, categorical, random_state)

    best_estimator = pipe
    best_params = None
    if grid_search:
        param_grid = {
            "clf__criterion": ["gini", "entropy", "log_loss"],
            "clf__max_depth": [None, 4, 6, 8, 10, 12, 16],
            "clf__min_samples_split": [2, 5, 10, 20],
            "clf__min_samples_leaf": [1, 2, 4, 8],
            "clf__class_weight": [None, "balanced"],
        }
        gs = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=5,
            n_jobs=-1,
            verbose=1,
        )
        gs.fit(X_train, y_train)
        best_estimator = gs.best_estimator_
        best_params = gs.best_params_
    else:
        best_estimator.fit(X_train, y_train)

    y_pred = best_estimator.predict(X_test)
    # For ROC-AUC get probabilities; fallback to decision function if needed
    if hasattr(best_estimator, "predict_proba"):
        y_proba = best_estimator.predict_proba(X_test)[:, 1]
    else:
        # DecisionTree supports predict_proba; this is a safeguard
        y_proba = best_estimator.decision_function(X_test)  # type: ignore[attr-defined]

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="binary", zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_proba)
    report = classification_report(y_test, y_pred, digits=4)

    # Save metrics
    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "best_params": best_params,
    }
    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(artifacts_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # ROC curve plot
    plt.figure(figsize=(4, 3))
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(plots_dir / "roc_curve.png", dpi=150)
    plt.close()

    # Persist model
    model_path = artifacts_dir / "decision_tree_model.joblib"
    joblib.dump(best_estimator, model_path)

    # Save one-hot feature names after fit
    ohe = best_estimator.named_steps["prep"].named_transformers_["cat"]
    cat_feature_names = list(ohe.get_feature_names_out())
    feature_names = cat_feature_names + infer_feature_types(df, "y")[0]
    with open(artifacts_dir / "feature_names.txt", "w", encoding="utf-8") as f:
        for name in feature_names:
            f.write(f"{name}\n")

    # Console summary
    print("== Metrics ==")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:\n")
    print(report)
    print(f"\nSaved model to: {model_path}")
    print(f"Artifacts saved under: {artifacts_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a Decision Tree on UCI Bank Marketing dataset."
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--grid-search",
        action="store_true",
        help="Enable GridSearchCV for hyperparameters",
    )
    args = parser.parse_args()

    data_dir, artifacts_dir, plots_dir = ensure_dirs()
    df = load_bank_marketing(data_dir)
    train_and_evaluate(
        df=df,
        artifacts_dir=artifacts_dir,
        plots_dir=plots_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        grid_search=args.grid_search,
    )


if __name__ == "__main__":
    main()


