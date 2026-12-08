import pytest

from rag.loaders import load


def test_csv_preserves_row_provenance(tmp_path):
    path = tmp_path / "products.csv"
    path.write_text('name,price\n"Plan, A",29\n', encoding="utf-8")
    docs = load(path)
    assert len(docs) == 1
    assert 'Plan, A' in docs[0].page_content
    assert docs[0].metadata == {"source": "products.csv", "row": 1, "kind": "record"}


def test_json_rejects_non_records(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('[1, 2]')
    with pytest.raises(ValueError, match="objects"):
        load(path)


def test_size_limit(tmp_path):
    path = tmp_path / "large.txt"
    path.write_text("abcdef")
    with pytest.raises(ValueError, match="size limit"):
        load(path, max_bytes=2)


def test_jsonl_records_and_chunk_provenance(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('{"id": 1, "notes": "' + ('word ' * 800) + '"}\n', encoding="utf-8")
    docs = load(path)
    assert len(docs) > 1
    assert all(doc.metadata["row"] == 1 for doc in docs)
    assert all(len(doc.page_content) <= 1200 for doc in docs)


def test_docx_tables_are_searchable(tmp_path):
    from docx import Document
    document = Document()
    document.add_paragraph("Policy")
    row = document.add_table(rows=1, cols=2).rows[0]
    row.cells[0].text = "Business"
    row.cells[1].text = "Priority support"
    path = tmp_path / "policy.docx"
    document.save(path)
    assert "Priority support" in load(path)[0].page_content
