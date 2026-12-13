import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)  

# Prawdziwy wiersz z danych (poniedziałek, ruch BENIGN)
SAMPLE_FILE = Path(__file__).parent / "sample_flow.json"
SAMPLE = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_ok():
    response = client.post("/predict", json=SAMPLE)
    assert response.status_code == 200
    assert response.json() == {"label": "BENIGN"}


def test_predict_wrong_type():
    bad = {**SAMPLE, "Flow Duration": "abc"}  # kopia SAMPLE z jedną zepsutą wartością
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
    
def test_predict_missing_feature():
    bad = dict(SAMPLE)
    del bad["Flow Duration"]
    response = client.post("/predict", json=bad)
    assert response.status_code == 422


def test_predict_unknown_feature():
    bad = {**SAMPLE, "Bledna cecha": 1}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
