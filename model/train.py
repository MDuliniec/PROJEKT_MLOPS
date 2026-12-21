import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from common import load_data, sanitize

ATTACK, BENIGN = "ATTACK", "BENIGN"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/cic_ids2017_clean.parquet"))
    p.add_argument("--features", type=Path, default=Path("features.json"))
    p.add_argument("--metrics-out", type=Path, default=Path("metrics.json"),
                   help="plik z metrykami (np. dla progu blokującego wdrożenie w CI)")
    p.add_argument("--experiment", default="ids")
    p.add_argument("--model-name", default=os.getenv("MODEL_NAME", "ids-model"))
    p.add_argument("--model-alias", default=os.getenv("MODEL_ALIAS", "champion"))
    p.add_argument("--register", action="store_true",
                   help="zarejestruj model w MLflow i ustaw alias")
    p.add_argument("--n-estimators", type=int, default=50)
    p.add_argument("--max-depth", type=int, default=20)
    p.add_argument("--min-samples-leaf", type=int, default=5)
    p.add_argument("--test-size", type=float, default=0.3)
    p.add_argument("--max-train-rows", type=int, default=None,
                   help="opcjonalnie: ogranicz zbiór treningowy (szybsze testy)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def evaluate(model, test, features):
    y_true = test["is_attack"].to_numpy()
    X = test[features]
    y_pred = (model.predict(X) == ATTACK).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "f1_attack": f1_score(y_true, y_pred, zero_division=0),
        "recall_attack": recall_score(y_true, y_pred, zero_division=0),
        "precision_attack": precision_score(y_true, y_pred, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "accuracy": float((y_true == y_pred).mean()),
    }
    if len(set(y_true)) == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, model.predict_proba(X)[:, list(model.classes_).index(ATTACK)])

    labels = test["Label"].to_numpy()
    for label in sorted(set(labels) - {"BENIGN"}):
        metrics[f"recall_{sanitize(label)}"] = float((y_pred[labels == label] == 1).mean())
    return {k: float(v) for k, v in metrics.items()}


def log_model(model, X_sample, name, register):
    sample = X_sample.astype("float64")
    signature = infer_signature(sample, model.predict(sample))
    kwargs = dict(sk_model=model, signature=signature, serialization_format="cloudpickle",
                  registered_model_name=name if register else None)
    try:
        return mlflow.sklearn.log_model(name="model", **kwargs)
    except TypeError:
        return mlflow.sklearn.log_model(artifact_path="model", **kwargs)


def main():
    args = parse_args()
    df, features = load_data(args.data, args.features)
    print(f"Dane: {df.shape}, cechy: {len(features)}")

    train, test = train_test_split(
        df, test_size=args.test_size, stratify=df["Label"], random_state=args.seed
    )
    if args.max_train_rows and len(train) > args.max_train_rows:
        train = train.sample(args.max_train_rows, random_state=args.seed)

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name="rf-baseline"):
        params = {
            "model": "RandomForest", "n_estimators": args.n_estimators,
            "max_depth": args.max_depth, "min_samples_leaf": args.min_samples_leaf,
            "class_weight": "balanced", "test_size": args.test_size, "seed": args.seed,
            "n_train": len(train), "n_test": len(test), "n_features": len(features),
        }
        mlflow.log_params(params)

        model = RandomForestClassifier(
            n_estimators=args.n_estimators, max_depth=args.max_depth,
            min_samples_leaf=args.min_samples_leaf, class_weight="balanced",
            n_jobs=-1, random_state=args.seed,
        )
        model.fit(train[features], np.where(train["is_attack"] == 1, ATTACK, BENIGN))

        metrics = evaluate(model, test, features)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            joblib.dump(model, path)
            metrics["model_size_mb"] = round(path.stat().st_size / 1e6, 2)

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(args.features))

        info = log_model(model, train[features].head(1000), args.model_name, args.register)

        if args.register:
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(
                args.model_name, args.model_alias, info.registered_model_version
            )
            print(f"Zarejestrowano: models:/{args.model_name}@{args.model_alias}")

    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nMetryki:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
