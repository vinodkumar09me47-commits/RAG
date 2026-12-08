"""Local, operator-controlled ingestion; never fetch URLs or execute generated SQL."""
import csv
import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load(path: Path, max_bytes: int = 10_000_000) -> list[Document]:
    if not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError("Missing file or file exceeds ingestion size limit")
    suffix = path.suffix.lower()
    name = path.name
    docs = []
    if suffix in {".csv", ".json", ".jsonl"}:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if suffix == ".csv":
                rows = list(csv.DictReader(stream))
            elif suffix == ".jsonl":
                rows = [json.loads(line) for line in stream if line.strip()]
            else:
                rows = json.load(stream)
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError("Structured input must be an array of objects or object rows")
        for index, row in enumerate(rows, 1):
            docs.append(Document(page_content=json.dumps(row, ensure_ascii=False),
                                 metadata={"source": name, "row": index, "kind": "record"}))
    elif suffix == ".pdf":
        from pypdf import PdfReader
        for index, page in enumerate(PdfReader(path).pages, 1):
            docs.append(Document(page_content=page.extract_text() or "",
                                 metadata={"source": name, "page": index, "kind": "document"}))
    elif suffix == ".docx":
        from docx import Document as WordDocument
        word = WordDocument(path)
        text = "\n".join(p.text for p in word.paragraphs)
        text += "\n" + "\n".join(" | ".join(c.text for c in r.cells)
                                  for t in word.tables for r in t.rows)
        docs.append(Document(page_content=text, metadata={"source": name, "kind": "document"}))
    elif suffix in {".txt", ".md"}:
        docs.append(Document(page_content=path.read_text(encoding="utf-8"),
                             metadata={"source": name, "kind": "document"}))
    else:
        raise ValueError("Supported formats: csv, json, jsonl, pdf, docx, txt, md")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    return splitter.split_documents([doc for doc in docs if doc.page_content.strip()])
