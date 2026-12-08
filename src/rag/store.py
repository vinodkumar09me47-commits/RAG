import hashlib
from contextlib import contextmanager
from functools import lru_cache

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, MetaData, String, Table, Text, create_engine, delete, select, text
from sqlalchemy.dialects.postgresql import JSONB, insert

from rag.config import settings

metadata = MetaData()
chunks = Table(
    "rag_chunks", metadata,
    Column("id", String, primary_key=True),
    Column("tenant", String, nullable=False, index=True),
    Column("source", String, nullable=False),
    Column("content", Text, nullable=False),
    Column("attributes", JSONB, nullable=False),
    Column("embedding", Vector(1536), nullable=False),
)


@lru_cache
def engine():
    return create_engine(settings().database_url, pool_pre_ping=True, pool_size=5,
                         max_overflow=10, connect_args={"connect_timeout": 10})


def initialize():
    with engine().begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        metadata.create_all(conn)


@contextmanager
def transaction(tenant: str):
    if not tenant or len(tenant) > 128:
        raise ValueError("Tenant must contain 1 to 128 characters")
    with engine().begin() as conn:
        conn.execute(text("SET LOCAL statement_timeout = '15000ms'"))
        yield conn


def replace_source(tenant, source, docs, vectors):
    if len(docs) != len(vectors):
        raise ValueError("Embedding count mismatch")
    with transaction(tenant) as conn:
        # Serialize replacements to avoid mixed source versions from concurrent ingestion.
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
                     {"key": f"{tenant}:{source}"})
        conn.execute(delete(chunks).where(chunks.c.tenant == tenant, chunks.c.source == source))
        rows = []
        for index, (doc, vector) in enumerate(zip(docs, vectors, strict=True)):
            key = f"{tenant}:{source}:{index}:{doc.page_content}".encode()
            rows.append(dict(id=hashlib.sha256(key).hexdigest(), tenant=tenant, source=source,
                             content=doc.page_content, attributes=doc.metadata, embedding=vector))
        if rows:
            conn.execute(insert(chunks), rows)


def retrieve(tenant, vector, k=6):
    with transaction(tenant) as conn:
        distance = chunks.c.embedding.cosine_distance(vector)
        query = select(chunks.c.id, chunks.c.content, chunks.c.attributes,
                       distance.label("distance")).where(chunks.c.tenant == tenant)
        return [dict(row) for row in conn.execute(query.order_by(distance).limit(k)).mappings()]
