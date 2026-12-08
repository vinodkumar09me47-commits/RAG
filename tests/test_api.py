import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://unused/unused")
os.environ.setdefault("API_KEYS", '{"test-secret":"tenant-a"}')

from fastapi.testclient import TestClient
from rag.api import app

client = TestClient(app)


def test_rejects_unauthenticated():
    assert client.post("/v1/query", json={"question": "Hello"}).status_code == 401


def test_tenant_comes_from_key(monkeypatch):
    def fake_answer(tenant, question, k):
        assert tenant == "tenant-a"
        return {"answer": "Supported", "sources": []}
    monkeypatch.setattr("rag.api.answer", fake_answer)
    response = client.post("/v1/query", headers={"X-API-Key": "test-secret"},
                           json={"question": "Hello"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Supported"


def test_limits_retrieval():
    assert client.post("/v1/query", headers={"X-API-Key": "test-secret"},
                       json={"question": "Hello", "k": 999}).status_code == 422
