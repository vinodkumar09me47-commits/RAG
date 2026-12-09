FROM python:3.12-slim
ENV PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml .
COPY src src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install . && useradd --create-home rag
USER rag
EXPOSE 8000
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
