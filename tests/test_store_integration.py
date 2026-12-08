"""Runs against a disposable PostgreSQL database when TEST_DATABASE_URL is set."""
import os
import uuid

import pytest
from langchain_core.documents import Document
from sqlalchemy import create_engine, delete

from rag import store


@pytest.fixture
def database(monkeypatch):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    db = create_engine(url)
    monkeypatch.setattr(store, "engine", lambda: db)
    store.initialize()
    tenants = [str(uuid.uuid4()), str(uuid.uuid4())]
    yield tenants
    with db.begin() as conn:
        conn.execute(delete(store.chunks).where(store.chunks.c.tenant.in_(tenants)))
    db.dispose()


def test_tenant_isolation_and_source_replacement(database):
    a, b = database
    vector = [1.0] + [0.0] * 1535
    for tenant, content in [(a, "old A"), (b, "private B")]:
        store.replace_source(tenant, "same.txt", [Document(page_content=content)], [vector])
    store.replace_source(a, "same.txt", [Document(page_content="new A")], [vector])
    assert [row["content"] for row in store.retrieve(a, vector)] == ["new A"]
    assert [row["content"] for row in store.retrieve(b, vector)] == ["private B"]


def test_failed_replacement_preserves_previous_source(database):
    a, _ = database
    vector = [1.0] + [0.0] * 1535
    store.replace_source(a, "same.txt", [Document(page_content="original")], [vector])
    with pytest.raises(Exception):
        store.replace_source(a, "same.txt", [Document(page_content="bad")], [[1.0]])
    assert store.retrieve(a, vector)[0]["content"] == "original"
