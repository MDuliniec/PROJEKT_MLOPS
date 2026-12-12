from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Flow(BaseModel):
    destination_port: int
    flow_duration: float
    total_fwd_packets: int

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(flow: Flow):
    return {"label": "BENIGN"}