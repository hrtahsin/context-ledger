from dataclasses import asdict
from unittest.mock import Mock, call

import pytest
from fastapi.testclient import TestClient

from contextledger.api import create_app
from contextledger.search import (
    QueryEncoder,
    RepositoryUnavailable,
    SearchHit,
    VectorRepository,
)

URL = "/api/v1/search"


def test_lifespan_reuses_encoder_and_returns_ordered_full_hits() -> None:
    encoder = Mock(spec=QueryEncoder, model_name="test-model")
    load_encoder = Mock(return_value=encoder)
    index = Mock(spec=VectorRepository)
    hits = [
        SearchHit(
            "one.pdf", 7, 2, 1, "1.2 Authority", "First full section.", 0.724312345
        ),
        SearchHit("two.pdf", 8, 2, 3, "1.2 Authority", "Another section.", 0.577234567),
    ]
    index.search.side_effect = [hits, hits[:1]]
    app = create_app(load_encoder=load_encoder, repository=index)
    load_encoder.assert_not_called()

    with TestClient(app) as client:
        load_encoder.assert_called_once_with()
        first = client.post(URL, json={"query": "  Who approves?\n"})
        second = client.post(URL, json={"query": "Next question", "k": 1})

    assert first.status_code == second.status_code == 200
    assert first.json() == {
        "query": "Who approves?",
        "k": 5,
        "hits": [
            {
                "source": "one.pdf",
                "document_id": 7,
                "chunk_number": 2,
                "page": 1,
                "heading": "1.2 Authority",
                "content": "First full section.",
                "similarity": 0.724312345,
            },
            asdict(hits[1]),
        ],
    }
    assert second.json() == {
        "query": "Next question",
        "k": 1,
        "hits": [asdict(hits[0])],
    }
    load_encoder.assert_called_once_with()
    assert encoder.embed_query.call_args_list == [
        call("Who approves?"),
        call("Next question"),
    ]
    assert index.search.call_args_list == [
        call(encoder.embed_query.return_value, model="test-model", k=k) for k in (5, 1)
    ]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": " \n\t "},
        {"query": None},
        {"query": 42},
        *({"query": "question", "k": k} for k in (0, -1, 21, True, 1.0, "5", None)),
    ],
)
def test_invalid_input_skips_inference_and_database(body: dict[str, object]) -> None:
    encoder = Mock(spec=QueryEncoder)
    index = Mock(spec=VectorRepository)
    with TestClient(
        create_app(load_encoder=lambda: encoder, repository=index)
    ) as client:
        assert client.post(URL, json=body).status_code == 422
    encoder.embed_query.assert_not_called()
    index.search.assert_not_called()


def test_empty_index_and_maximum_k() -> None:
    index = Mock(spec=VectorRepository)
    index.search.return_value = []
    with TestClient(create_app(load_encoder=Mock(), repository=index)) as client:
        response = client.post(URL, json={"query": "question", "k": 20})
    assert response.status_code == 200
    assert response.json() == {"query": "question", "k": 20, "hits": []}


def test_unavailable_index_returns_generic_503() -> None:
    index = Mock(spec=VectorRepository)
    index.search.side_effect = RepositoryUnavailable("internal database details")
    with TestClient(create_app(load_encoder=Mock(), repository=index)) as client:
        response = client.post(URL, json={"query": "question"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Search index unavailable."}
