from rag import service


class FakeEmbeddings:
    def embed_query(self, text):
        return [0.0] * 1536


def test_empty_retrieval_does_not_call_model(monkeypatch):
    monkeypatch.setattr(service, "embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(service, "retrieve", lambda *args: [])
    result = service.answer("a", "What is the price?", 3)
    assert result["sources"] == []
    assert "enough information" in result["answer"]


def test_rejects_invented_citations(monkeypatch):
    monkeypatch.setattr(service, "embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(service, "retrieve", lambda *args: [
        {"id": "real-id", "content": "Fact", "attributes": {}, "distance": 0.1}])

    class FakeModel:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            return service.GeneratedAnswer(answer="Invented", citation_ids=["invented-id"])

    monkeypatch.setattr(service, "ChatOpenAI", FakeModel)
    result = service.answer("a", "Question?", 3)
    assert result["sources"] == []
    assert "could not" in result["answer"]
