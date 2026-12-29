from collections.abc import Iterator
from unittest.mock import Mock, create_autospec

import pytest
from fastapi.testclient import TestClient

from contextledger.api import create_app
from contextledger.contracts import CitationKey, GeneratedAnswer
from contextledger.llm import GenerationUnavailable, LLMProvider
from contextledger.search import (
    QueryEncoder,
    RepositoryUnavailable,
    SearchHit,
    VectorRepository,
)

URL = "/api/v1/answer"
HIT = SearchHit("policy.pdf", 7, 2, 1, "1.2 Authority", "Director approval.", 0.5772)


@pytest.fixture
def encoder() -> Mock:
    return Mock(spec=QueryEncoder, model_name="test-model")


@pytest.fixture
def index() -> Mock:
    repository = Mock(spec=VectorRepository)
    repository.search.return_value = [HIT]
    return repository


@pytest.fixture
def provider() -> Mock:
    return create_autospec(LLMProvider, instance=True)


@pytest.fixture
def client(encoder: Mock, index: Mock, provider: Mock) -> Iterator[TestClient]:
    app = create_app(
        load_encoder=lambda: encoder, repository=index, llm_provider=provider
    )
    with TestClient(app) as session:
        yield session


def test_answer_and_search_share_one_encoder_and_keep_separate_contracts(
    encoder: Mock, index: Mock, provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An explicitly injected provider must bypass even invalid environment settings.
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "invalid")
    load = Mock(return_value=encoder)
    provider.generate.return_value = GeneratedAnswer(
        status="answered",
        answer="Director approval is required.",
        citations=(CitationKey(document_id=7, chunk_number=2),),
    )
    app = create_app(load_encoder=load, repository=index, llm_provider=provider)
    with TestClient(app) as client:
        response = client.post(URL, json={"query": "  Who approves?\n"})
        search = client.post("/api/v1/search", json={"query": "Another question"})

    assert response.status_code == 200
    assert response.json() == {
        "status": "answered",
        "answer": "Director approval is required.",
        "citations": [
            {
                "document_id": 7,
                "chunk_number": 2,
                "source": "policy.pdf",
                "page": 1,
                "section": "1.2",
            }
        ],
    }
    assert search.status_code == 200
    assert set(search.json()) == {"query", "k", "hits"}
    load.assert_called_once_with()
    assert encoder.embed_query.call_count == 2
    assert index.search.call_args_list[0].kwargs["k"] == 5
    provider.generate.assert_called_once_with(query="Who approves?", evidence=(HIT,))


@pytest.mark.parametrize("key", [None, "  "])
def test_unconfigured_app_keeps_search_available(
    encoder: Mock, index: Mock, key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", key)
    app = create_app(load_encoder=lambda: encoder, repository=index)
    with TestClient(app) as client:
        response = client.post(URL, json={"query": "Who approves?"})
        encoder.embed_query.assert_not_called()
        index.search.assert_not_called()
        assert (
            client.post("/api/v1/search", json={"query": "Question"}).status_code == 200
        )
    assert response.status_code == 503
    assert response.json() == {"detail": "Answer generation is not configured."}


def test_answer_contract_is_documented_without_exposing_provider_models(
    client: TestClient,
) -> None:
    schema = client.get("/openapi.json").json()
    operation = schema["paths"][URL]["post"]
    body = operation["requestBody"]["content"]["application/json"]["schema"]
    result = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert body["$ref"].endswith("/AnswerRequest")
    assert result["$ref"].endswith("/AnswerResponse")
    assert {"422", "502", "503"} <= operation["responses"].keys()
    assert "GeneratedAnswer" not in schema["components"]["schemas"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": " \n\t"},
        {"query": "Question", "k": 0},
        {"query": "Question", "k": 21},
        {"query": "Question", "k": True},
        {"query": "Question", "k": "5"},
        {"query": "Question", "evidence": ["client-supplied content"]},
    ],
)
def test_invalid_request_stops_before_retrieval(
    payload: dict[str, object],
    client: TestClient,
    encoder: Mock,
    index: Mock,
    provider: Mock,
) -> None:
    assert client.post(URL, json=payload).status_code == 422
    encoder.embed_query.assert_not_called()
    index.search.assert_not_called()
    provider.generate.assert_not_called()


def test_empty_index_skips_generation(
    client: TestClient, index: Mock, provider: Mock
) -> None:
    index.search.return_value = []
    response = client.post(URL, json={"query": "Question", "k": 20})
    assert response.status_code == 200
    assert response.json() == {
        "status": "insufficient_evidence",
        "answer": "No passages were retrieved for this question.",
        "citations": [],
    }
    assert index.search.call_args.kwargs["k"] == 20
    provider.generate.assert_not_called()


def test_dependency_failures_are_distinct_and_sanitized(
    client: TestClient, index: Mock, provider: Mock
) -> None:
    index.search.side_effect = [RepositoryUnavailable("private DB details"), [HIT]]
    provider.generate.side_effect = GenerationUnavailable("private provider details")
    unavailable = client.post(URL, json={"query": "Question"})
    provider.generate.assert_not_called()
    failure = client.post(URL, json={"query": "Question"})
    assert unavailable.status_code == failure.status_code == 503
    assert unavailable.json() == {"detail": "Search index unavailable."}
    assert failure.json() == {"detail": "Answer generation unavailable."}


@pytest.mark.parametrize(
    ("status", "answer", "citations"),
    [
        ("unknown", "Private output", []),
        ("answered", "   ", [{"document_id": 7, "chunk_number": 2}]),
        ("answered", "Uncited", []),
        ("insufficient_evidence", "Unknown", [{"document_id": 7, "chunk_number": 2}]),
        ("answered", "Missing key", [{"chunk_number": 2}]),
        ("answered", "Unknown key", [{"document_id": 7, "chunk_number": 3}]),
        (
            "answered",
            "Fabricated page",
            [{"document_id": 7, "chunk_number": 2, "page": 9}],
        ),
    ],
)
def test_malformed_provider_output_is_never_returned(
    status: str,
    answer: str,
    citations: list[dict[str, int]],
    client: TestClient,
    provider: Mock,
) -> None:
    provider.generate.return_value = {
        "status": status,
        "answer": answer,
        "citations": citations,
    }
    response = client.post(URL, json={"query": "Who approves?"})
    assert response.status_code == 502
    assert response.json() == {"detail": "Invalid answer from provider."}
