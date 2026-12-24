from fastapi.testclient import TestClient
from app.main import app
client=TestClient(app)
def test_health_or_missing_model():
 assert client.get("/health").status_code in (200,503)
def test_metrics():
 r=client.get("/metrics"); assert r.status_code==200; assert "prediction_requests_total" in r.text
