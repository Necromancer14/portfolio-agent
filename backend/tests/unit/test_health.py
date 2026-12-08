from fastapi.testclient import TestClient

from app.main import app


def test_t0_1_health_returns_status_and_version() -> None:
    """T0.1: GET /health -> 200, body has status and version."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["version"], str) and body["version"]
