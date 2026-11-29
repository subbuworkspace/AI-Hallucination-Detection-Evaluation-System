from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_evaluate_rejects_empty_fields():
    response = client.post("/evaluate", json={"context": "", "answer": "An answer"})
    assert response.status_code == 422
