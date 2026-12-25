"""Test obciążeniowy API: udaje wielu klientów wysyłających przepływy na /predict.

Użycie (z folderu api, przy działającym API):
    locust -f loadtest/locustfile.py --host http://127.0.0.1:8000
"""

import json
from pathlib import Path

from locust import HttpUser, between, task

SAMPLE_FILE = Path(__file__).parent.parent / "tests" / "sample_flow.json"
SAMPLE = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))


class ApiUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def predict(self):
        self.client.post("/predict", json=SAMPLE)
