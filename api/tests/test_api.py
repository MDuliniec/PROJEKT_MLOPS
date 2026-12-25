import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import build_app

HERE = Path(__file__).parent
SAMPLE = json.loads((HERE / "sample_flow.json").read_text(encoding="utf-8"))
FEATURES = json.loads(
    (HERE.parent / "app" / "features.json").read_text(encoding="utf-8")
)


class FakeModel:
    """Udawany model do testów (mock): nie potrzebuje MLflow, odpowiada ustaloną etykietą."""

    def __init__(self, label="BENIGN"):
        self.label = label
        self.last_table = None  # tu zapamiętamy, co API przekazało modelowi

    def predict(self, table):
        self.last_table = table
        return [self.label] * len(table)


def make_client(model=None):
    return TestClient(build_app(model or FakeModel(), FEATURES))


def test_health():
    response = make_client().get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_ok():
    response = make_client().post("/predict", json=SAMPLE)
    assert response.status_code == 200
    assert response.json() == {"label": "BENIGN"}


def test_predict_returns_model_answer():
    response = make_client(FakeModel(label="ATTACK")).post("/predict", json=SAMPLE)
    assert response.json() == {"label": "ATTACK"}


def test_predict_passes_data_to_model():
    model = FakeModel()
    make_client(model).post("/predict", json=SAMPLE)
    assert list(model.last_table.columns) == FEATURES
    assert model.last_table.iloc[0].to_dict() == SAMPLE


def test_predict_wrong_type():
    bad = {**SAMPLE, "Flow Duration": "abc"}
    response = make_client().post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_missing_feature():
    bad = dict(SAMPLE)
    del bad["Flow Duration"]
    response = make_client().post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_unknown_feature():
    bad = {**SAMPLE, "Bledna cecha": 1}
    response = make_client().post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_infinity_rejected():
    body = json.dumps({**SAMPLE, "Flow Bytes/s": float("inf")})
    headers = {"Content-Type": "application/json"}
    response = make_client().post("/predict", content=body, headers=headers)
    assert response.status_code == 422


def test_metrics_count_predictions():
    client = make_client(FakeModel(label="TEST"))
    client.post("/predict", json=SAMPLE)
    client.post("/predict", json=SAMPLE)
    text = client.get("/metrics").text
    assert 'ids_predictions_total{label="TEST"} 2.0' in text
