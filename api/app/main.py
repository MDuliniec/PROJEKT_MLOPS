import math
import os
import time

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import ConfigDict, create_model

# Liczniki dla Prometheusa: co się dzieje z zapytaniami na /predict
REQUESTS = Counter("ids_requests_total", "Liczba zapytań na /predict", ["status"])
LATENCY = Histogram("ids_request_seconds", "Czas odpowiedzi /predict w sekundach")
PREDICTIONS = Counter("ids_predictions_total", "Odpowiedzi modelu", ["label"])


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

    @app.middleware("http")
    async def measure(request: Request, call_next):
        if request.url.path != "/predict":
            return await call_next(request)
        start = time.perf_counter()
        status = 500  # zostanie, jeśli kod niżej się wywali
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            LATENCY.observe(time.perf_counter() - start)
            REQUESTS.labels(status=str(status)).inc()

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(flow: Flow):
        values = flow.model_dump()
        if not all(math.isfinite(v) for v in values.values()):
            raise HTTPException(
                status_code=422, detail="Wartości nie mogą być inf ani NaN"
            )
        table = pd.DataFrame([values])
        label = str(model.predict(table)[0])
        PREDICTIONS.labels(label=label).inc()
        return {"label": label}

    return app


def create_app():
    """Start usługi: wczytaj model z MLflow, odczytaj z niego listę cech, zbuduj API."""
    model = load_model()
    features = model.metadata.get_input_schema().input_names()
    return build_app(model, features)
