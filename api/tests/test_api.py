from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)  


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_ok():
    response = client.post(
        "/predict",
        json={"destination_port": 80, "flow_duration": 0, "total_fwd_packets": 0},
    )
    assert response.status_code == 200
    assert response.json() == {"label": "BENIGN"}


def test_predict_wrong_type():
    response = client.post(
        "/predict",
        json={"destination_port": 80, "flow_duration": 0, "total_fwd_packets": "abc"},
    )
    assert response.status_code == 422