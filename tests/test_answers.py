"""Exercise the answer service with recorded evidence and a scripted provider."""

from typing import Any
from unittest.mock import create_autospec

import pytest

from contextledger.answers import AnswerService, Retriever
from contextledger.contracts import CitationKey, GeneratedAnswer
from contextledger.llm import InvalidGeneration, LLMProvider
from contextledger.search import SearchHit


def policy_case(
    baseline: dict[str, Any], policy: list[dict[str, Any]], case_id: str, k: int
) -> tuple[str, list[SearchHit]]:
    """Replay the recorded ranks using the original ingestion order for chunk IDs."""
    case = next(case for case in baseline["cases"] if case["id"] == case_id)
    chunks = {
        row["heading"].split()[0]: (number, row)
        for number, row in enumerate(policy, start=1)
    }
    hits = []
    for observed in case["observed"][:k]:
        number, row = chunks[observed["section"]]
        hits.append(
            SearchHit(
                document_id=42,
                chunk_number=number,
                similarity=observed["similarity"],
                **row,
            )
        )
    return case["query"], hits


def test_laptop_passes_all_ranked_evidence_and_resolves_only_cited_sources(
    baseline: dict[str, Any], policy: list[dict[str, Any]]
) -> None:
    query, hits = policy_case(baseline, policy, "laptop", 5)
    retriever = create_autospec(Retriever, instance=True)
    retriever.search.return_value = hits
    llm = create_autospec(LLMProvider, instance=True)
    llm.generate.return_value = GeneratedAnswer(
        status="answered",
        answer=(
            "The order must wait for supplier clearance. The department director "
            "must approve CAD 15,000. Separately, all laptops must be registered."
        ),
        citations=tuple(CitationKey(document_id=42, chunk_number=n) for n in (4, 2, 7)),
    )

    result = AnswerService(retriever, llm).answer(query, 5)

    retriever.search.assert_called_once_with(query, 5)
    llm.generate.assert_called_once_with(query=query, evidence=tuple(hits))
    assert result.status == "answered"
    assert result.answer == llm.generate.return_value.answer
    assert [(c.section, c.page) for c in result.citations] == [
        ("2.1", 2),
        ("1.2", 1),
        ("3.1", 3),
    ]
    assert all(c.source == baseline["source"] for c in result.citations)


@pytest.mark.parametrize(
    ("case_id", "k", "sections", "message"),
    [
        (
            "vacation",
            5,
            ["3.2", "3.3", "1.2", "2.2", "1.1"],
            "The policy does not specify a paid vacation entitlement.",
        ),
        (
            "laptop",
            3,
            ["3.1", "2.1", "1.3"],
            "The retrieved sections do not establish the required approval level.",
        ),
    ],
)
def test_provider_can_report_missing_evidence_despite_search_matches(
    baseline: dict[str, Any],
    policy: list[dict[str, Any]],
    case_id: str,
    k: int,
    sections: list[str],
    message: str,
) -> None:
    query, hits = policy_case(baseline, policy, case_id, k)
    retriever = create_autospec(Retriever, instance=True)
    retriever.search.return_value = hits
    llm = create_autospec(LLMProvider, instance=True)
    llm.generate.return_value = GeneratedAnswer(
        status="insufficient_evidence", answer=message, citations=()
    )

    result = AnswerService(retriever, llm).answer(query, k)

    assert [hit.heading.split()[0] for hit in hits] == sections
    llm.generate.assert_called_once_with(query=query, evidence=tuple(hits))
    assert result.model_dump(mode="json") == {
        "status": "insufficient_evidence",
        "answer": message,
        "citations": [],
    }


def test_citation_keys_are_scoped_to_one_request_and_include_the_document() -> None:
    first = SearchHit("a.pdf", 8, 1, 2, "Approval policy", "First section.", 0.75)
    second = SearchHit("b.pdf", 9, 1, 4, "Approval policy", "Second section.", 0.65)
    retriever = create_autospec(Retriever, instance=True)
    retriever.search.side_effect = [[first, second], [first]]
    llm = create_autospec(LLMProvider, instance=True)
    llm.generate.return_value = GeneratedAnswer(
        status="answered",
        answer="An answer based on the second document.",
        citations=(CitationKey(document_id=9, chunk_number=1),),
    )
    service = AnswerService(retriever, llm)

    citation = service.answer("First question", 2).citations[0]
    assert (citation.source, citation.page, citation.section) == (
        "b.pdf",
        4,
        "Approval policy",
    )
    with pytest.raises(InvalidGeneration):
        service.answer("Different question", 1)
