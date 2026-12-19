"""Rejestruje w MLflow ATRAPĘ modelu, żeby API miało co wczytać, zanim powstanie model Kuby.

Atrapa przyjmuje te same 77 kolumn co prawdziwy model i zawsze odpowiada "BENIGN".

Użycie (z folderu api, przy działającym serwerze MLflow):
    python scripts/register_dummy_model.py
"""

import json
import os
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

MODEL_NAME = "ids-model"  # te same nazwy co w chartcie Helm Bartka
MODEL_ALIAS = "champion"

api_dir = Path(__file__).resolve().parent.parent
sample_file = api_dir / "tests" / "sample_flow.json"
sample = json.loads(sample_file.read_text(encoding="utf-8"))

# Dwa wiersze w formacie, jaki będzie wysyłać API: tabelka z 77 kolumnami
X = pd.DataFrame([sample, sample])
y = ["BENIGN", "ATTACK"]

# Atrapa: "model", który zawsze mówi BENIGN
model = DummyClassifier(strategy="constant", constant="BENIGN")
model.fit(X, y)

# Adres serwera MLflow: domyślnie lokalny, ale można podać inny (np. ten na klastrze)
tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("atrapa-modelu")

with mlflow.start_run(run_name="atrapa"):
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        input_example=X.head(1),  # MLflow zapamięta, jakie kolumny przyjmuje model
        registered_model_name=MODEL_NAME,
    )

version = info.registered_model_version
MlflowClient().set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, version)

print(f"Zarejestrowano {MODEL_NAME} w wersji {version} z aliasem '{MODEL_ALIAS}'.")
