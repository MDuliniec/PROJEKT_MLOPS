import json
from pathlib import Path

from fastapi import FastAPI
from pydantic import ConfigDict, create_model


FEATURES_FILE = Path(__file__).parent / "features.json"
FEATURES = json.loads(FEATURES_FILE.read_text(encoding="utf-8"))

Flow = create_model(
    "Flow",
    __config__=ConfigDict(extra="forbid"),
    **{name: (float, ...) for name in FEATURES},
)

app = FastAPI()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(flow: Flow):
    return {"label": "BENIGN"}  