from pathlib import Path

import typer

from rag.service import ingest
from rag.store import initialize

app = typer.Typer()


@app.command()
def init_db():
    """Initialize database schema using an operator credential."""
    initialize()
    typer.echo("Database initialized")


@app.command()
def ingest_file(path: Path, tenant: str = typer.Option(...)):
    """Atomically replace a source (identified by filename) for a tenant."""
    typer.echo(f"Indexed {ingest(tenant, path)} chunks")
