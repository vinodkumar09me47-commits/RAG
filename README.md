# LangChain RAG for structured and unstructured data

Production-oriented starter using FastAPI, LangChain, OpenAI GPT-4.1 mini and PostgreSQL/pgvector. Model selection is configurable. CSV, JSON and JSONL rows become searchable records; PDF, DOCX, Markdown and text become overlapping chunks. Answers include source filenames and row/page provenance. This is retrieval over records, not an analytics SQL agent: exact totals and cross-table joins require a separate reviewed query layer.

## Quick start (Docker)

1. Copy `.env.example` to `.env`. Set `OPENAI_API_KEY` and replace the example API key with a random secret (at least 32 bytes). Keep `.env` private.
2. Run `docker compose up --build -d`.
3. Run `docker compose exec api rag init-db`.
4. Run `docker compose exec api rag ingest-file data/products.csv --tenant demo`.
5. Run `docker compose exec api rag ingest-file data/policy.md --tenant demo`.
6. Query the API:

```bash
curl http://localhost:8000/v1/query \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: YOUR_RANDOM_SECRET' \
  -d '{"question":"What does the Business Plan cost and how quickly does support respond?","k":6}'
```

PowerShell users can use `Invoke-RestMethod` with the same JSON and headers. Health endpoints: `/health/live` and `/health/ready`; readiness requires initialized database tables. Ingestion runs explicitly through the operator CLI, outside request handling. Add private files under `data/private/` (ignored by Git). The same filename replaces the previous source atomically within one tenant; use unique filenames for distinct sources. Image-only PDFs need OCR before ingestion.

## Chatbot interface

After ingestion, open **http://localhost:8000**. Connect with the RAG API secret (a key in the `API_KEYS` JSON mapping in `.env`), then ask questions. The OpenAI key stays server-side. Your RAG secret and conversation stay in tab memory; refreshing requires reconnecting and clears the conversation. New conversation clears the current history. Disconnect also clears the secret.

The chatbot shows source filenames with page or row references. It supports follow-ups by sending up to eight recent messages to the server, which rewrites the question before tenant-scoped retrieval. This adds a model call for follow-ups. Source chips identify evidence; they do not download private documents. Generated answers are rendered as plain text to avoid executing document or model-provided HTML. For public deployment, retain the deployment controls below and use TLS.

After upgrading from the API-only version, rebuild with `docker compose up --build -d api`. Existing database content is preserved.

The chatbot's **Answer in** selector chooses English, Tamil or the question's language for each request. It defaults to English and takes precedence over previous conversation language and server defaults. API clients can send `language: "en"`, `"ta"` or `"auto"`. When omitted, `ANSWER_LANGUAGE` in `.env` supplies the default (`ta` for Tamil, `en` for English, `auto` to follow the question), and an explicit request in the question can override that default. Recreate the API container after changing `.env`; existing documents do not need to be re-ingested. Tamil PDFs need extractable Unicode text; scanned pages require OCR before ingestion.

If package downloads are unavailable during the rebuild, use the previously working image with the local source override:

```powershell
docker compose -f compose.yaml -f compose.local.yaml up -d --no-build --force-recreate api
```

This requires an existing API image with the project's dependencies already installed. The override mounts `src/` read-only and loads the updated chatbot code via `PYTHONPATH`; it does not change database storage or expose the database port. Use the same two `-f` options for later Compose commands in this mode. Source changes take effect after restarting the API. This is a local development setup; a production release still requires a successful image build.

## Local development

Python 3.11+ and PostgreSQL 16 with pgvector are required. Run `python -m venv .venv`, activate it, then `pip install -e ".[dev]"`. Start the database with `docker compose -f compose.yaml -f compose.dev.yaml up -d db` to expose it at localhost:55432. Configure `.env`, then `rag init-db`, `rag ingest-file data/products.csv --tenant demo`, and `uvicorn rag.api:app --reload`. Run `pytest -q` for offline tests. The standard Docker setup keeps the database internal to avoid Windows host-port conflicts; the API uses port 8000.

## Design and isolation

`loaders.py` validates formats, preserves provenance and chunks text. `service.py` embeds input, retrieves tenant-filtered evidence and requests a structured answer. `store.py` uses parameterized SQL, transactional source replacement, bounded DB statements and advisory locks for concurrent replacements. `api.py` binds each key to a tenant server-side. Clients cannot choose tenants. Source IDs returned by the model are validated against retrieved evidence. Tenant filtering is enforced in application queries; database row-level security is not configured.

Embeddings use 1536 dimensions. Changing embedding models requires clearing/rebuilding the index and evaluating retrieval quality; never mix incompatible embedding spaces. Retrieval currently uses exact cosine search with a tenant index, appropriate for a modest corpus. Benchmark before adding an HNSW index: approximate indexes and tenant filters need recall testing. Parsed chunks are limited before embedding, with per-file limits; only ingest trusted operator-supplied files. File size limits alone do not protect against compressed archive bombs, so isolate parsers for hostile documents.

## Deployment requirements

This repository provides production foundations, not a certified production deployment. Before exposing it:

- Put an authenticated TLS gateway in front of the API with per-key rate limits, concurrency limits and request deadlines. Ports default to loopback. Rotate keys through a secrets manager; use your identity provider for larger deployments.
- Use managed PostgreSQL with TLS, backups and restore drills. Replace local development credentials. Run schema initialization with an operator role; grant the runtime role only SELECT/INSERT/DELETE on `rag_chunks`, not extension or schema creation rights.
- Add deployment-specific metrics, tracing, alerting and a durable ingestion queue if ingestion is offered to users. Avoid logging prompts, document contents or API keys. No prompt content is logged by the application; independently review provider and infrastructure retention.
- Treat source text as hostile. Prompt instructions and citation checks reduce some failures but cannot guarantee factual grounding or prevent every prompt injection. Evaluate with held-out questions, no-answer cases, conflicting records, malicious documents and cross-tenant probes.
- Pin a reviewed dependency lockfile and container digest in your release pipeline after resolving for your target platform. CI exercises offline behavior and PostgreSQL integration tests; perform live OpenAI smoke tests before release.

Database tests verify tenant isolation, source replacement and rollback after failed writes against a disposable pgvector database. Set `TEST_DATABASE_URL` to run them locally; without it, they skip. Never point tests at a production database. CI provisions its own database and does not require an OpenAI key.

There is no public upload route, arbitrary URL ingestion or model-generated SQL execution. Structured retrieval can omit relevant rows, so do not use it for exhaustive financial or operational reporting.

## References

- [LangChain OpenAI integration](https://docs.langchain.com/oss/python/integrations/llms/openai)
- [GPT-4.1 mini API model](https://developers.openai.com/api/docs/models/gpt-4.1-mini)
