import logging
import secrets
import uuid

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from sqlalchemy import text

from rag.config import settings
from rag.service import answer
from rag.store import engine

app = FastAPI(title="Tenant-scoped RAG", version="0.1.0", docs_url=None, redoc_url=None)
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
logger = logging.getLogger("rag")


def tenant(key: str | None = Depends(key_header)):
    for expected, tenant_id in settings().api_keys.items():
        if key and secrets.compare_digest(key, expected):
            return tenant_id
    raise HTTPException(401, "Invalid API key")


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    k: int = Field(default=6, ge=1, le=12)


@app.get("/health/live")
def live():
    return {"status": "ok"}


@app.get("/health/ready")
def ready():
    try:
        with engine().connect() as conn:
            conn.execute(text("SELECT 1 FROM rag_chunks LIMIT 1"))
        return {"status": "ready"}
    except Exception:
        raise HTTPException(503, "Database unavailable or schema not initialized") from None


@app.post("/v1/query")
def query(body: Query, tenant_id: str = Depends(tenant)):
    request_id = str(uuid.uuid4())
    try:
        return {"request_id": request_id, **answer(tenant_id, body.question, body.k)}
    except Exception:
        logger.error("query_failed request_id=%s", request_id)
        raise HTTPException(503, f"Query unavailable; request_id={request_id}") from None
