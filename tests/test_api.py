from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "assistant": "Megan"}


def test_status_endpoint():
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert data["assistant"] == "Megan"
    assert "friendly" in data["personas"]
    assert isinstance(data["intent_model_loaded"], bool)


def test_calculator_intent():
    res = client.post("/api/chat", json={"message": "15% of 200"})
    assert res.status_code == 200
    data = res.json()
    assert data["source"] == "intent"
    assert "30" in data["reply"]


def test_arithmetic_intent():
    res = client.post("/api/chat", json={"message": "12 * 8 + 4"})
    assert res.status_code == 200
    data = res.json()
    assert data["source"] == "intent"
    assert "100" in data["reply"]


def test_stream_chat():
    res = client.post("/api/chat/stream", json={"message": "25 * 4"})
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]
    assert '"done": true' in res.text
