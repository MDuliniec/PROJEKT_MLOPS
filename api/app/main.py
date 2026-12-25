import math
import os

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import ConfigDict, create_model


def load_model():
    """Wczytuje model z rejestru MLflow. Skąd i jaki – mówią zmienne środowiskowe."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    name = os.environ.get("MODEL_NAME", "ids-model")
    alias = os.environ.get("MODEL_ALIAS", "champion")
    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.pyfunc.load_model(f"models:/{name}@{alias}")


def build_app(model, features):
    """Buduje API wokół podanego modelu i listy cech, które ten model przyjmuje."""
    # "Formularz" budowany z listy cech: każda cecha to wymagana liczba
    Flow = create_model(
        "Flow",
        __config__=ConfigDict(extra="forbid"),  # nieznane pole -> błąd 422
        **{name: (float, ...) for name in features},
    )

    app = FastAPI()

    @app.get("/health")
    async def health():  # poza kolejką zapytań do modelu
        return {"status": "ok"}

    @app.post("/predict")
    def predict(flow: Flow):
        values = flow.model_dump()
        if not all(math.isfinite(v) for v in values.values()):
            raise HTTPException(
                status_code=422, detail="Wartości nie mogą być inf ani NaN"
            )
        table = pd.DataFrame([values])
        label = model.predict(table)[0]
        return {"label": str(label)}

    return app


def create_app():
    """Start usługi: wczytaj model z MLflow, odczytaj z niego listę cech, zbuduj API."""
    model = load_model()
    features = model.metadata.get_input_schema().input_names()
    return build_app(model, features)
