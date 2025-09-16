from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from src.schema import FEATURES, TARGET
from src.data_prep import load_and_clean
from src.utils import load_yaml, save_json

def main():
    root = Path(__file__).resolve().parents[1]
    cfg = load_yaml(root / "config.yaml")

    df = load_and_clean(root / cfg["dataset_path"])

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    num_cols = [c for c, t in FEATURES.items() if t == "numeric"]
    cat_cols = [c for c, t in FEATURES.items() if t == "categorical"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    model = LogisticRegression(max_iter=200, random_state=cfg["random_state"])

    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg["test_size"], random_state=cfg["random_state"], stratify=y
    )

    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= cfg["threshold"]).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "n_test": int(len(y_test))
    }

    # Save artifacts
    model_path = root / cfg["model_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    save_json(metrics, root / cfg["metrics_path"])
    print("Saved model ->", model_path)
    print("Saved metrics ->", root / cfg["metrics_path"])
    print("Metrics:", metrics)

if __name__ == "__main__":
    main()
