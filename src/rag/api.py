import logging
import secrets
import uuid
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import APIKeyHeader
from fastapi.responses import FileResponse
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


class Turn(BaseModel):
    role: str = Field(pattern=r"^(user|assistant)$")
    content: str = Field(min_length=1, max_length=2000)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=4000, pattern=r"\S")
    k: int = Field(default=6, ge=1, le=12)
    history: list[Turn] = Field(default_factory=list, max_length=10)
    language: Literal["auto", "ta", "en"] | None = None


STATIC = Path(__file__).parent / "static"
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; "
                               "connect-src 'self'; img-src 'self'; frame-ancestors 'none'; "
                               "base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


@app.get("/", include_in_schema=False)
def chatbot():
    return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)


@app.get("/assets/{filename}", include_in_schema=False)
def asset(filename: str):
    if filename not in {"chat.css", "chat.js"}:
        raise HTTPException(404, "Asset not found")
    return FileResponse(STATIC / filename, headers={"X-Content-Type-Options": "nosniff"})


@app.get("/v1/session")
def session(tenant_id: str = Depends(tenant)):
    return {"status": "connected"}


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
        if body.language is not None:
            result = answer(tenant_id, body.question, body.k,
                            history=[turn.model_dump() for turn in body.history],
                            language=body.language)
        elif body.history:
            result = answer(tenant_id, body.question, body.k,
                            history=[turn.model_dump() for turn in body.history])
        else:
            result = answer(tenant_id, body.question, body.k)
        return {"request_id": request_id, **result}
    except Exception:
        logger.error("query_failed request_id=%s", request_id)
        raise HTTPException(503, f"Query unavailable; request_id={request_id}") from None
