from app.generation.generator import AnswerGenerator, FALLBACK_ANSWER


def test_parse_and_validate_handles_malformed_json():
    result = AnswerGenerator._parse_and_validate("not valid json {{{", valid_chunk_ids={"c1"})
    assert result == FALLBACK_ANSWER


def test_parse_and_validate_handles_valid_response():
    raw = '{"answer": "test answer", "grounded": true, "confidence": 0.8, "citations": [{"chunk_id": "c1", "relevance": 0.9}]}'
    result = AnswerGenerator._parse_and_validate(raw, valid_chunk_ids={"c1", "c2"})
    assert result.answer == "test answer"
    assert result.grounded is True
    assert result.confidence == 0.8
    assert result.citations[0].chunk_id == "c1"


def test_parse_and_validate_drops_hallucinated_citations():
    raw = '{"answer": "x", "grounded": true, "confidence": 0.5, "citations": [{"chunk_id": "does-not-exist", "relevance": 1.0}]}'
    result = AnswerGenerator._parse_and_validate(raw, valid_chunk_ids={"c1"})
    assert result.citations == []


def test_parse_and_validate_clamps_confidence_to_valid_range():
    raw = '{"answer": "x", "grounded": true, "confidence": 5.0, "citations": []}'
    result = AnswerGenerator._parse_and_validate(raw, valid_chunk_ids=set())
    assert result.confidence == 1.0


def test_parse_and_validate_handles_missing_fields():
    raw = "{}"
    result = AnswerGenerator._parse_and_validate(raw, valid_chunk_ids=set())
    assert result.answer == FALLBACK_ANSWER.answer
    assert result.grounded is False


def test_generate_returns_fallback_for_empty_contexts():
    generator = object.__new__(AnswerGenerator)  # bypass __init__, no API client needed
    result = generator.generate("some query", [])
    assert result == FALLBACK_ANSWER


def test_generate_handles_api_failure(monkeypatch):
    generator = object.__new__(AnswerGenerator)
    generator.model = "test-model"
    generator._api_key = "fake-key"

    class FailingClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("API unavailable")

    generator._client = FailingClient()
    from app.schemas.models import RetrievedChunk
    contexts = [RetrievedChunk(chunk_id="c1", text="context", score=0.9, metadata={})]

    result = generator.generate("query", contexts, max_retries=0)
    assert result == FALLBACK_ANSWER
