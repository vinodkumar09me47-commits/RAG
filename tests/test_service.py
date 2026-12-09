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


def test_follow_up_retrieves_using_resolved_question(monkeypatch):
    seen = []

    class RecordingEmbeddings:
        def embed_query(self, question):
            seen.append(question)
            return [0.0] * 1536

    def rewrite(question, history):
        assert question == "Explain that simply"
        assert history[0]["content"] == "ISO 27001 requirements"
        return "Explain ISO 27001 requirements in simple language"

    monkeypatch.setattr(service, "resolve_question", rewrite)
    monkeypatch.setattr(service, "embeddings", lambda: RecordingEmbeddings())
    monkeypatch.setattr(service, "retrieve", lambda *args: [])
    service.answer("a", "Explain that simply", 6,
                   history=[{"role": "user", "content": "ISO 27001 requirements"}])
    assert seen == ["Explain ISO 27001 requirements in simple language"]


def test_tamil_no_evidence_response(monkeypatch):
    config = service.settings().model_copy(update={"answer_language": "ta"})
    monkeypatch.setattr(service, "settings", lambda: config)
    monkeypatch.setattr(service, "embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(service, "retrieve", lambda *args: [])
    result = service.answer("a", "இந்த ஆவணத்தின் முக்கிய கருத்து என்ன?", 6)
    assert result["sources"] == []
    assert "போதுமான தகவல் இல்லை" in result["answer"]


def test_english_selection_overrides_tamil_default_and_preserves_original(monkeypatch):
    import json
    config = service.settings().model_copy(update={"answer_language": "ta"})
    monkeypatch.setattr(service, "settings", lambda: config)
    monkeypatch.setattr(service, "embeddings", lambda: FakeEmbeddings())
    monkeypatch.setattr(service, "resolve_question", lambda *args: "ISO requirements")
    monkeypatch.setattr(service, "retrieve", lambda *args: [
        {"id": "real", "content": "தமிழ் ஆவணம்", "attributes": {}, "distance": .1}])

    class FakeModel:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            assert "Write the entire answer in English." in messages[0].content
            payload = json.loads(messages[1].content)
            assert payload["original_current_question"] == "Explain that in English"
            assert payload["standalone_search_question"] == "ISO requirements"
            return service.GeneratedAnswer(answer="English answer", citation_ids=["real"])

    monkeypatch.setattr(service, "ChatOpenAI", FakeModel)
    result = service.answer("a", "Explain that in English", 6,
                            history=[{"role": "user", "content": "ISO"}], language="en")
    assert result["answer"] == "English answer"
    assert result["sources"][0]["id"] == "real"
